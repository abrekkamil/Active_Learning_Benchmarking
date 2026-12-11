import torch
import torch.nn.functional as F
import numpy as np
import time
import datetime
from typing import List, Dict, Tuple, Optional
import os
import json

from torch.utils.data import DataLoader, Subset

from .models import UNetModel, PolicyNet
from .utils import setup_logging, set_seed, universal_collate
from .data_modules.factory import load_dataset
from .cold_start_strategies import ColdStartStrategies
from .models import build_model
from .models.utils import _ensure_rgb
from .revision_protocol import train_steps, log_test_curve

import wandb

class MixedDataset(torch.utils.data.Dataset):

    def __init__(self, dataset_train, dataset_pool, samples):
        self.dataset_train = dataset_train
        self.dataset_pool = dataset_pool
        self.samples = samples  # list of ("train"/"pool", idx)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        source, idx = self.samples[i]

        if source == "train":
            return self.dataset_train[idx]

        elif source == "pool":
            return self.dataset_pool[idx]

        else:
            raise ValueError(f"Unknown source: {source}")
        

class ActiveLearningSystemRL:
    """
    Reinforcement Learning–based Active Learning system
    Compatible with ActiveLearningConfig and existing datasets.
    """

    def __init__(self, config,  skip_cold_start: bool = False):
        self.system_start_time = datetime.datetime.now()
        self.config = config
        set_seed(config.seed)
        self.cycle = 0
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() and config.use_cuda else "cpu"
        )
        self.prev_score = None
        self.best_score = 0.0

        self.logger = setup_logging(f"{config.experiment_name}_RL")
        self._init_results_path()
        # --------------------
        # Datasets
        # --------------------
        self.dataset_train = load_dataset(config, split="train")
        self.dataset_val   = load_dataset(config, split="val")
        self.dataset_test  = load_dataset(config, split="test")
        self.dataset_pool = None
        if config.pool:
            self.dataset_pool = load_dataset(config, split="pool")
        # --------------------
        # Models
        # --------------------
        self.oracle_model = build_model(
            config.model_name,
            num_classes=config.num_classes,
            device=self.device,
            config=config,
        )
        self.main_model = build_model(
            config.model_name,
            num_classes=config.num_classes,
            device=self.device,
            config=config,
        )


        # --------------------
        # RL policy
        # --------------------
        # Infer bottleneck dimension dynamically
        sample_img, _ = self.dataset_train[0]
        sample_img = sample_img.unsqueeze(0).to(self.device)

        with torch.no_grad():
            feat = self.oracle_model.model.get_bottleneck_features(sample_img)

        bottleneck_dim = feat.shape[1]

        self.state_dim = bottleneck_dim + 3  # +3 for uncertainty features
        self.policy = PolicyNet(
            self.state_dim,
            hidden_dim=self.config.policy_hidden,
            num_budget_options=len(self.config.budget_options),
        ).to(self.device)
        self.policy_optimizer = torch.optim.Adam(
            self.policy.parameters(),
            lr=getattr(config, "policy_lr", 1e-4),
        )

        self.entropy_beta = getattr(config, "entropy_beta", 1e-3)
        self.policy_temp = getattr(config, "policy_temp", 1.0)

        # --------------------
        # Pools
        # --------------------
        train_indices = list(range(len(self.dataset_train)))
        pool_indices = list(range(len(self.dataset_pool))) if config.pool else []
        all_samples = [("train", i) for i in train_indices] + \
              [("pool", i) for i in pool_indices]
        
        self.total_samples = len(all_samples)
        
        if skip_cold_start:
            # FULL DATASET (upper bound)
            self.labeled_indices = all_samples
            self.unlabeled_indices = []

            self.logger.info(
                "RL AL initialized with FULL dataset (skip cold start)"
            )

        else:
            n_init = (
                int(config.initial_labeled * len(train_indices))
                if config.initial_labeled <= 1
                else int(config.initial_labeled)
            )

            cold_start = ColdStartStrategies(self.dataset_train, config)

            labeled_train = cold_start.apply(
                strategy_name=config.cold_start_strategy,
                n_samples=n_init,
                all_indices=train_indices
            )
            self.labeled_indices = [("train", i) for i in labeled_train]

            self.unlabeled_indices = [
                s for s in all_samples if s not in self.labeled_indices
            ]

            self.logger.info(
                f"RL AL initialized with {len(self.labeled_indices)} labeled "
                f"and {len(self.unlabeled_indices)} unlabeled samples"
            )

        if getattr(self.config, "match_static_budget", False):
            qs = self.config.query_size
            step = int(qs * self.total_samples) if qs <= 1 else int(qs)
            n0 = len(self.labeled_indices)
            self.config.total_label_cap = n0 + step * self.config.al_cycles
        # --------------------
        # Tracking
        # --------------------
        self.reward_baseline = 0.0
        self.baseline_momentum = 0.9

        # reward_mode: "f1" = original marginal-F1 reward | "damage" = ours
        self.reward_mode      = getattr(config, "reward_mode", "f1").strip().lower()
        self.reward_eff_lambda  = getattr(config, "reward_eff_lambda", 0.5)
        self.reward_rare_lambda = getattr(config, "reward_rare_lambda", 0.5)
        self.reward_recall_w    = getattr(config, "reward_recall_w", 0.4)
        self.reward_scale       = getattr(config, "reward_scale", 10.0)
        self._stage_alpha       = getattr(config, "reward_stage_alpha", 0.5)
        self._stage_gain_ema    = None
        self.prev_damage_score  = None
        self._pool_crack_mean   = 0.0
        self._sel_crack_mean    = 0.0

        valid_reward_modes = {"f1", "damage"}
        if self.reward_mode not in valid_reward_modes:
            raise ValueError(
                f"Unknown reward_mode={self.reward_mode!r}. "
                f"Expected one of {sorted(valid_reward_modes)}."
            )
        if self.reward_mode == "damage" and self.config.task != "segmentation":
            raise ValueError(
                "reward_mode='damage' currently supports semantic "
                "segmentation only."
            )
        
        self.logger.info(f"Reward mode: {self.reward_mode}")

        self.history = {}
        self._last_test_metrics = None
        # revision: record the initial labelled set and the size of R
        self.history["initial_labeled"] = [list(s) for s in self.labeled_indices]
        if getattr(self.config, "_initial_set_source", None):   # addendum E
            self.history["initial_set_source"] = self.config._initial_set_source
        self.history["reward_set_size"] = len(self.dataset_val)
        self.history["rl_selector"] = getattr(config, "rl_selector", "policy")
        self.history["budget_schedule"] = getattr(config, "budget_schedule", None)

        self.logger.info(
            f"RL AL initialized with {len(self.labeled_indices)} labeled samples"
        )
        # --------------------
        # Train oracle model (ONCE)
        # --------------------
        self.logger.info("Training oracle model on initial labeled set")

        oracle_dataset = MixedDataset(
            self.dataset_train,
            self.dataset_pool,
            self.labeled_indices
        )
        for ep in range(self.config.oracle_epochs):
            self.oracle_model.train_epoch(
                oracle_dataset, ep, self.config.oracle_epochs
            )
        # revision: log the oracle's own updates (the non-RL arms have no oracle)
        bs = getattr(self.config, "batch_size", 8)
        self.history["oracle_updates"] = int(
            self.config.oracle_epochs * ((len(self.labeled_indices) + bs - 1) // bs))

        self.oracle_model.eval()
        for p in self.oracle_model.model.parameters():
            p.requires_grad = False
    # ==========================================================
    # Feature + uncertainty → state
    # ==========================================================
    def set_labeled_indices(self, labeled_indices: List[Tuple[str, int]]):
        """
        Manually set the initial labeled pool (override cold start).
        Useful for cold start experiments and ablations.
        """
        all_samples = [("train", i) for i in range(len(self.dataset_train))]
        if self.config.pool:
            all_samples += [("pool", i) for i in range(len(self.dataset_pool))]

        self.labeled_indices = list(labeled_indices)
        self.unlabeled_indices = [
            i for i in all_samples if i not in self.labeled_indices
        ]

        self.logger.info(
            f"Manually set labeled pool: "
            f"{len(self.labeled_indices)} labeled, "
            f"{len(self.unlabeled_indices)} unlabeled"
        )
    def get_primary_metric(self, task, metrics):

        if task == "segmentation":
            return metrics.get("f1", 0)

        if task == "instance_segmentation":
            return metrics.get("mask_AP", 0)

        if task == "detection":
            return metrics.get("bbox_AP", 0)
        if task == "multilabel_classification":
            return metrics.get("macro_f1", metrics.get("map", 0))
        

        return 0

    def _get_sample_name(self, source, idx):

        dataset = self.dataset_train if source == "train" else self.dataset_pool

        if hasattr(dataset, "coco"):
            img_id = dataset.ids[idx]
            return dataset.coco.imgs[img_id]["file_name"]

        return f"{source}_{idx}"   

    def forward_model(self, images):
        try:
            # HuggingFace-style (SegFormer)
            return self.oracle_model.model(pixel_values=images)
        except TypeError:
            # Torchvision / U-Net style
            return self.oracle_model.model(images)

    def _compute_state(self, images: torch.Tensor):

        with torch.no_grad():

            feats = self.oracle_model.model.get_bottleneck_features(images).detach()

            outputs = self.forward_model(images)

            # =========================
            # INSTANCE SEGMENTATION
            # =========================
            if self.config.task == "instance_segmentation":

                entropy_list = []
                confidence_list = []
                margin_list = []

                for out in outputs:

                    scores = out["scores"]

                    if len(scores) == 0:
                        entropy_list.append(torch.tensor(0.0, device=self.device))
                        confidence_list.append(torch.tensor(0.0, device=self.device))
                        margin_list.append(torch.tensor(0.0, device=self.device))
                        continue
                    
                    denom = scores.sum() + 1e-8
                    probs = scores / denom

                    entropy = -(probs * torch.log(probs + 1e-8)).sum()

                    confidence = scores.mean()

                    if len(scores) > 1:
                        top2 = torch.topk(scores, 2, dim=1).values
                        margin = (top2[:, 0] - top2[:, 1]).mean(dim=[1,2])
                    else:
                        margin = scores[0]

                    entropy_list.append(entropy)
                    confidence_list.append(confidence)
                    margin_list.append(margin)

                entropy = torch.stack(entropy_list)
                confidence = torch.stack(confidence_list)
                margin = torch.stack(margin_list)


            elif self.config.task == "multilabel_classification":
 
                # outputs is [B, num_classes] raw logits
                logits = outputs
                probs  = torch.sigmoid(logits)             # [B, C]  independent
 
                # Mean binary entropy across all labels → [B]
                eps = 1e-8
                entropy    = -(probs * torch.log(probs + eps)
                               + (1 - probs) * torch.log(1 - probs + eps)).mean(dim=1)
 
                # Mean confidence = mean of max(p, 1-p) across classes → [B]
                confidence = torch.max(probs, 1 - probs).values.mean(dim=1)
 
                # Margin = distance from 0.5, averaged across classes → [B]
                margin = (probs - 0.5).abs().mean(dim=1)

                
            # =========================
            # SEMANTIC SEGMENTATION
            # =========================
            else:
                if hasattr(outputs, "logits"):
                    logits = outputs.logits
                elif isinstance(outputs, dict) and "out" in outputs:
                    logits = outputs["out"]
                elif isinstance(outputs, torch.Tensor):
                    logits = outputs
                else:
                    raise ValueError(f"Unknown model output format: {type(outputs)}")
                if logits.shape[-2:] != images.shape[-2:]:
                    logits = F.interpolate(logits, size=images.shape[-2:], mode="bilinear", align_corners=False)
                probs = F.softmax(logits, dim=1)
                crack_frac = (probs.argmax(dim=1) == 1).float().mean(dim=[1, 2])  # (B,)

                entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1).mean(dim=[1,2])

                confidence = probs.max(dim=1).values.mean(dim=[1,2])

                margin = torch.topk(probs, 2, dim=1).values
                margin = (margin[:,0] - margin[:,1]).mean(dim=[1,2])

            uncertainty = torch.stack(
                [entropy, 1.0 - confidence, 1.0 - margin],
                dim=1
            )
            if self.config.task not in ("instance_segmentation", "multilabel_classification"):
                return torch.cat([feats, uncertainty], dim=1), crack_frac
            return torch.cat([feats, uncertainty], dim=1), torch.zeros(feats.shape[0], device=self.device)
    # ==========================================================
    # RL query step
    # ==========================================================
    def query(self):

        if len(self.unlabeled_indices) == 0:
            return [], None, None, None

        # ==========================================================
        # Build pool
        # ==========================================================
        unlabeled_dataset = MixedDataset(
            self.dataset_train,
            self.dataset_pool,
            self.unlabeled_indices
        )

        loader = DataLoader(
            unlabeled_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            collate_fn=universal_collate
        )

        states, crack_fracs = [], []
        with torch.no_grad():
            for images, _ in loader:
                images = [_ensure_rgb(img) for img in images]
                images = torch.stack(images).to(self.device)
                st, cf = self._compute_state(images)
                states.append(st); crack_fracs.append(cf)
        states = torch.cat(states, dim=0).detach()
        crack_fracs = torch.cat(crack_fracs, dim=0).detach()

        # ==========================================================
        # Candidate Filtering
        # ==========================================================
        entropy_scores = states[:, -3]

        candidate_ratio = getattr(self.config, "candidate_ratio", 0.2)
        top_k = int(candidate_ratio * len(entropy_scores))
        top_k = max(1, min(top_k, len(entropy_scores)))

        _, candidate_idx = torch.topk(entropy_scores, top_k)

        candidate_states = states[candidate_idx]

        candidate_pool = [
            self.unlabeled_indices[i] for i in candidate_idx.tolist()
        ]

        if getattr(self.config, "rl_selector", "policy") == "groupc":
            # revision Group C stage 3: frozen budget/stop and image-choice policies (src/groupc/hook.py)
            from .groupc import hook as groupc_hook
            return groupc_hook.query(self, candidate_pool)

        # ==========================================================
        # Policy Forward
        # ==========================================================
        global_state = candidate_states.mean(dim=0)
        image_logits, budget_logits = self.policy(candidate_states, global_state)

        # ==========================================================
        # Query size
        # ==========================================================
#         log_prob_budget = torch.tensor(0.0, device=self.device)
#         entropy_budget  = torch.tensor(0.0, device=self.device)

        schedule = getattr(self.config, "budget_schedule", None)
        if schedule:
            # revision (scheduled selector): budget taken from a fixed list, cycle 1 = first entry
            k = self.cycle - 1
            budget = int(schedule[k]) if 0 <= k < len(schedule) else 0
            log_prob_budget = torch.tensor(0.0, device=self.device)
            entropy_budget = torch.tensor(0.0, device=self.device)

        elif getattr(self.config, "dynamic_query_size", False):

            qs = self.config.query_size
            base = int(qs * self.total_samples) if qs <= 1 else int(qs)
            base = max(1, base)

            lo = getattr(self.config, "dyn_scale_min", 0.5)
            hi = getattr(self.config, "dyn_scale_max", 1.5)
            scale = lo + (hi - lo) * torch.sigmoid(budget_logits)
            budget = int(scale.item() * base)
            ratio = torch.sigmoid(budget_logits)
            log_prob_budget = torch.log(ratio + 1e-12)
            entropy_budget = -(ratio * torch.log(ratio + 1e-12) +
                               (1 - ratio) * torch.log(1 - ratio + 1e-12))
            cap = getattr(self.config, "total_label_cap", None)
            if cap is not None:
                remaining_cycles = max(1, self.config.al_cycles - self.cycle + 1)
                allowance = cap - len(self.labeled_indices)
                fair_share = max(1, allowance // remaining_cycles)
                budget = min(budget, fair_share * 2, allowance)


        else:
            qs = self.config.query_size
            budget = int(qs * self.total_samples) if qs <= 1 else int(qs)
            log_prob_budget = torch.tensor(0.0, device=self.device)
            entropy_budget  = torch.tensor(0.0, device=self.device)

        budget = max(0, min(budget, len(candidate_pool)))
        if budget == 0:
            self.logger.info("Budget exhausted; no further acquisition.")
            return [], None, None, None

        # ==========================================================
        # Image Sampling
        # ==========================================================
        budget = int(budget)
        selector = getattr(self.config, "rl_selector", "policy")
        if selector == "random_in_candidates":
            # revision control: same entropy filter, then a uniform pick (no learned policy)
            g = torch.Generator().manual_seed(int(self.config.seed) * 1000 + int(self.cycle))
            selected_pos = torch.randperm(len(candidate_pool), generator=g)[:budget].to(self.device)
            log_prob_sum, entropy = None, None
        elif selector == "policy":
            image_probs = F.softmax(
                image_logits.squeeze() / self.policy_temp,
                dim=0
            )

            image_probs = image_probs.clamp_min(1e-12)

            selected_pos = torch.multinomial(
                image_probs,
                num_samples=budget,
                replacement=False,
            )

            log_prob_images = torch.log(image_probs[selected_pos]).sum()

            log_prob_sum = log_prob_images + log_prob_budget

            entropy_images = -(image_probs * torch.log(image_probs)).sum()

            entropy = entropy_images + entropy_budget
        else:
            raise ValueError(f"Unknown rl_selector={selector!r}")

        selected_indices = [
            candidate_pool[i] for i in selected_pos.tolist()
        ]
        self._pool_crack_mean = float(crack_fracs.mean())
        self._sel_crack_mean  = float(crack_fracs[candidate_idx][selected_pos].mean())
        self.logger.info(f"CrackDensity | selected={self._sel_crack_mean:.4f} pool={self._pool_crack_mean:.4f}")
        selected_samples_info = []

        for source, idx in selected_indices:

            name = self._get_sample_name(source, idx)

            selected_samples_info.append({
                "source": source,
                "index": idx,
                "name": name
    })
        self.logger.info(f"Selected {len(selected_indices)} samples with budget {budget}")
        self.logger.info(f"Selected samples: {selected_samples_info}")
        self.history.setdefault("selected_samples", []).append(selected_samples_info)
        n_train = sum(1 for s,_ in selected_indices if s == "train")
        n_pool = sum(1 for s,_ in selected_indices if s == "pool")
        self.logger.info(
            f"Selected {len(selected_indices)} samples "
            f"({n_train} train, {n_pool} pool)"
        )

        self.history.setdefault("selected_train_count", []).append(n_train)
        self.history.setdefault("selected_pool_count", []).append(n_pool)
        self.history.setdefault("cycle_budget", []).append(budget)

        return selected_indices, log_prob_sum, entropy, budget
    

    def get_damage_metric(self, metrics):
        """Recall-weighted crack score. f1/recall are already crack-class (pos_label=1)."""
        w = self.reward_recall_w
        return w * metrics.get("recall", 0.0) + (1 - w) * metrics.get("f1", 0.0)

    def compute_reward(self, eval_metrics, budget):
        if self.reward_mode != "damage":
            score = self.get_primary_metric(self.config.task, eval_metrics)
            prev, self.prev_score = self.prev_score, score
            if prev is None: return 0.0
            return float(np.clip(score - prev, -0.1, 0.1))

        score = self.get_damage_metric(eval_metrics)
        prev, self.prev_damage_score = self.prev_damage_score, score
        if prev is None: return 0.0
        raw_gain = score - prev

        if self._stage_gain_ema is None: self._stage_gain_ema = raw_gain
        else: self._stage_gain_ema = ((1 - self._stage_alpha) * self._stage_gain_ema
                                      + self._stage_alpha * raw_gain)
        r_perf = raw_gain - self._stage_gain_ema

        init_budget = max(1, int(self.config.initial_labeled * len(self.dataset_train))
                          if self.config.initial_labeled <= 1 else int(self.config.initial_labeled))
        r_eff  = raw_gain / (budget / init_budget + 1e-8)
        r_rare = self._sel_crack_mean - self._pool_crack_mean   # >0 = denser than random

        reward = r_perf + self.reward_eff_lambda * r_eff + self.reward_rare_lambda * r_rare
        reward = float(np.clip(reward * self.reward_scale, -0.1, 0.1))
        self.logger.info(f"RewardComponents | raw={raw_gain:.4f} ema={self._stage_gain_ema:.4f} "
                         f"r_perf={r_perf:.4f} r_eff={r_eff:.4f} r_rare={r_rare:.4f} reward={reward:.4f}")
        for k, v in [
            ("reward_raw_gain", raw_gain),
            ("reward_r_perf", r_perf),
            ("reward_r_eff", r_eff),
            ("reward_r_rare", r_rare),
            ("reward_pool_crack_mean", self._pool_crack_mean),
            ("reward_selected_crack_mean", self._sel_crack_mean),
        ]:
            self.history.setdefault(k, []).append(float(v))
        return reward
    
    # ==========================================================
    # One AL cycle
    # ==========================================================
    def run_cycle(self):
        pool_size_before_query = len(self.unlabeled_indices)
        # Query
        self.policy_temp = max(
        self.config.policy_temp_end,
        self.config.policy_temp_start * (0.95 ** self.cycle)
        )
            
        new_indices, log_prob_sum, entropy, budget = self.query()
        if len(new_indices) == 0:
            self.logger.info("No samples selected this cycle.")
            self.cycle += 1
            return
        self.labeled_indices.extend(new_indices)
        new_set = set(new_indices)
        self.unlabeled_indices = [
            s for s in self.unlabeled_indices if s not in new_set
        ]

        # TrainSubset
        labeled_dataset = MixedDataset(
                self.dataset_train,
                self.dataset_pool,
                self.labeled_indices
            )            

        n_steps = self._steps_for_cycle()
        if n_steps:
            eval_metrics = self._train_fixed_steps(labeled_dataset, n_steps)
        else:
          for ep in range(self.config.epochs_per_cycle):
            epoch_start = time.time()
            train_metrics = self.main_model.train_epoch(labeled_dataset, ep, self.config.epochs_per_cycle)
            eval_metrics = self.main_model.evaluate(self.dataset_val)
            epoch_time = time.time() - epoch_start

            self._log_metrics(
                epoch=ep,
                train_metrics=train_metrics,
                eval_metrics=eval_metrics,
                epoch_time=epoch_time,
            )

            self.save_results()
            current_score = self.get_primary_metric(self.config.task, eval_metrics)
            if current_score > self.best_score:
                self.best_score = current_score
                self._save_ckpt("best", ep, current_score)


        reward = self.compute_reward(eval_metrics, budget)

        cost_penalty = 0.0
        if getattr(self.config, "dynamic_query_size", False):
            cost_penalty = self.config.cost_lambda * (
                budget / max(1, pool_size_before_query)
            )
            reward -= cost_penalty

        self.history.setdefault(
            "reward_cost_penalty", []
        ).append(float(cost_penalty))

        self.history.setdefault(
            "reward_final", []
        ).append(float(reward))
        # Policy update ONLY if a query actually happened
        advantage = torch.tensor(0.0, device=self.device)
        if log_prob_sum is not None:
            advantage = reward - self.reward_baseline
            advantage = torch.tensor(advantage, device=self.device)
            # Policy update
            self.reward_baseline = (
            self.baseline_momentum * self.reward_baseline
            + (1 - self.baseline_momentum) * reward)

            loss = -(advantage * log_prob_sum) - self.entropy_beta * entropy

            self.policy_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.0)
            self.policy_optimizer.step()

        else:
            self.logger.info("No policy update (no query this cycle)")

        self.logger.info("Reward: {:.4f} | Baseline: {:.4f} | Advantage: {:.4f}".format(
            reward, self.reward_baseline, advantage))
        
                    
        self.cycle += 1

    # ==========================================================
    # Full run
    # ==========================================================
    def run(self):
        run_start_time = datetime.datetime.now()
        self.logger.info("Starting RL Active Learning")

        # Warm-up
        labeled_dataset = MixedDataset(
            self.dataset_train,
            self.dataset_pool,
            self.labeled_indices
        )
        n_steps = self._steps_for_cycle()
        if n_steps:
            eval_metrics = self._train_fixed_steps(labeled_dataset, n_steps)
        else:
          for ep in range(self.config.initial_training_epoch):
            epoch_start = time.time()
            train_metrics = self.main_model.train_epoch(labeled_dataset, ep, self.config.initial_training_epoch)

            eval_metrics = self.main_model.evaluate(self.dataset_val)
            epoch_time = time.time() - epoch_start
            self._log_metrics(
                epoch=ep,
                train_metrics=train_metrics,
                eval_metrics=eval_metrics,
                epoch_time=epoch_time,
            )

            self.save_results()
        self.cycle += 1

        self.prev_score = self.get_primary_metric(self.config.task, eval_metrics)
        self.prev_damage_score = self.get_damage_metric(eval_metrics)
        for cycle in range(self.config.al_cycles):
            self.logger.info(f"\n=== Reinforcement AL Cycle {cycle + 1}/{self.config.al_cycles} ===")
            self.run_cycle()

        run_time = str(datetime.datetime.now() - run_start_time)
        self.logger.info(f"RL Active Learning completed in {run_time}")
        self.history["run_time"] = run_time
        system_time = str(datetime.datetime.now() - self.system_start_time)
        self.logger.info(f"Total system time: {system_time}")
        self.history["system_time"] = system_time
        if getattr(self.config, "ckpt_rule", "best_overall") == "last":
            # revision: the reported model is the one at the end of the last cycle
            self.history["final_model"] = "last"
            self._save_ckpt("last", 0, float("nan"))
            if self._last_test_metrics is not None:
                test_metrics = self._last_test_metrics
            else:
                test_metrics = self.main_model.evaluate(self.dataset_test)
        else:
            try:
                self._load_ckpt("best")
                self.logger.info("Loaded best-on-val checkpoint for final test evaluation.")
            except Exception as e:
                self.logger.info(f"No best checkpoint to load ({e}); "
                                 f"evaluating current model on test.")

            test_metrics = self.main_model.evaluate(self.dataset_test)
        self.history["final_test_metrics"] = test_metrics
        for k, v in test_metrics.items():
            if isinstance(v, (int, float)):
                self.history.setdefault(f"final_test_{k}", []).append(float(v))
        self.logger.info(
            "FINAL TEST | F1 {:.4f} | dice {:.4f} | mIoU {:.4f}".format(
                float(test_metrics.get("f1", 0.0)),
                float(test_metrics.get("dice", 0.0)),
                float(test_metrics.get("mean_iou", 0.0)),
            )
        )

        self.save_results()
        return self.history


    # ==========================================================
    # Revision protocol helpers (fixed steps, per-cycle test curve)
    # ==========================================================
    def _steps_for_cycle(self):
        warm = int(getattr(self.config, "warmup_steps", 0) or 0)
        per = int(getattr(self.config, "steps_per_cycle", 0) or 0)
        if self.cycle == 0:
            return warm if warm > 0 else (per if per > 0 else None)
        return per if per > 0 else None

    def _train_fixed_steps(self, labeled_dataset, n_steps):
        t0 = time.time()
        train_metrics = train_steps(self.main_model, labeled_dataset, n_steps, self.config,
                                    desc=f"cycle {self.cycle}")
        eval_metrics = self.main_model.evaluate(self.dataset_val)   # R: the reward reads this
        self._log_metrics(epoch=0, train_metrics=train_metrics,
                          eval_metrics=eval_metrics, epoch_time=time.time() - t0)
        self.history.setdefault("updates", []).append(train_metrics["updates"])
        self.history["updates_total"] = int(sum(self.history["updates"]))
        if "bn_recompute_time" in train_metrics:   # addendum B
            self.history.setdefault("bn_recompute_time", []).append(train_metrics["bn_recompute_time"])
        score = self.get_primary_metric(self.config.task, eval_metrics)
        if getattr(self.config, "ckpt_rule", "best_overall") == "best_overall" and score > self.best_score:
            self.best_score = score
            self._save_ckpt("best", 0, score)
        if getattr(self.config, "eval_test_each_cycle", False):
            self._last_test_metrics = log_test_curve(
                self, self.main_model, len(self.labeled_indices), len(self.dataset_val))
        if getattr(self.config, "save_cycle_ckpts", False):
            self._save_ckpt(f"cycle{self.cycle:02d}", 0, score)
        self.save_results()
        return eval_metrics

    def _log_reward(self, reward=None):
        self.history.setdefault("Reward", []).append(reward)
        self.logger.info(f"=== Reward {reward} ===")

    def _log_metrics(self, epoch, train_metrics, eval_metrics, epoch_time):

        global_epoch = epoch + self.cycle * self.config.epochs_per_cycle

        self.history.setdefault("epoch", []).append(epoch)
        self.history.setdefault("global_epoch", []).append(global_epoch)
        self.history.setdefault("cycle", []).append(self.cycle)
        self.history.setdefault("epoch_time", []).append(epoch_time)
        self.history.setdefault("train_loss", []).append(train_metrics["train_loss"])
        self.history.setdefault("labeled_count", []).append(len(self.labeled_indices))

        # ==========================================
        # Semantic segmentation
        # ==========================================
        if self.config.task == "segmentation":

            f1 = eval_metrics.get("f1", 0)
            dice = eval_metrics.get("dice", 0)
            miou = eval_metrics.get("mean_iou", 0)

            self.history.setdefault("val_F1", []).append(f1)
            self.history.setdefault("val_dice", []).append(dice)
            self.history.setdefault("val_mean_iou", []).append(miou)

            self.logger.info(
                f"Epoch {epoch+1} | "
                f"Loss: {train_metrics['train_loss']:.4f} | "
                f"F1: {f1:.4f} | "
                f"Dice: {dice:.4f} | "
                f"Mean IoU: {miou:.4f} | "
                f"Labeled: {len(self.labeled_indices)}"
            )

            if self.config.use_wandb:
                log_to_wandb(
                    {
                        "epoch": epoch + 1,
                        "global_epoch": global_epoch,
                        "cycle": self.cycle,
                        "train_loss": train_metrics["train_loss"],
                        "val_F1": f1,
                        "val_dice": dice,
                        "val_mean_iou": miou,
                        "labeled_count": len(self.labeled_indices),
                    },
                    step=global_epoch,
                )


        # ==========================================
        # Instance segmentation
        # ==========================================
        elif self.config.task in ["instance_segmentation", "detection"]:

            mask_ap = eval_metrics.get("mask_AP", 0)
            bbox_ap = eval_metrics.get("bbox_AP", 0)

            self.history.setdefault("val_mask_AP", []).append(mask_ap)
            self.history.setdefault("val_bbox_AP", []).append(bbox_ap)

            self.logger.info(
                f"Epoch {epoch+1} | "
                f"Loss: {train_metrics['train_loss']:.4f} | "
                f"Mask AP: {mask_ap:.4f} | "
                f"BBox AP: {bbox_ap:.4f} | "
                f"Labeled: {len(self.labeled_indices)}"
            )

            if self.config.use_wandb:
                log_to_wandb(
                    {
                        "epoch": epoch + 1,
                        "global_epoch": global_epoch,
                        "cycle": self.cycle,
                        "train_loss": train_metrics["train_loss"],
                        "val_mask_AP": mask_ap,
                        "val_bbox_AP": bbox_ap,
                        "labeled_count": len(self.labeled_indices),
                    },
                    step=global_epoch,
                )
        # ==========================================
        # Multi-label classification
        # ==========================================
        elif self.config.task == "multilabel_classification":
 
            macro_f1 = eval_metrics.get("macro_f1", 0)
            micro_f1 = eval_metrics.get("micro_f1", 0)
            map_score = eval_metrics.get("map", 0)
            hamming  = eval_metrics.get("hamming_loss", 0)
 
            self.history.setdefault("val_macro_f1", []).append(macro_f1)
            self.history.setdefault("val_micro_f1", []).append(micro_f1)
            self.history.setdefault("val_map", []).append(map_score)
            self.history.setdefault("val_hamming_loss", []).append(hamming)
 
            self.logger.info(
                f"Epoch {epoch+1} | "
                f"Loss: {train_metrics['train_loss']:.4f} | "
                f"Macro-F1: {macro_f1:.4f} | "
                f"Micro-F1: {micro_f1:.4f} | "
                f"mAP: {map_score:.4f} | "
                f"Hamming: {hamming:.4f} | "
                f"Labeled: {len(self.labeled_indices)}"
            )
 
            if self.config.use_wandb:
                log_to_wandb(
                    {
                        "epoch": epoch + 1,
                        "global_epoch": global_epoch,
                        "cycle": self.cycle,
                        "train_loss": train_metrics["train_loss"],
                        "val_macro_f1": macro_f1,
                        "val_micro_f1": micro_f1,
                        "val_map": map_score,
                        "val_hamming_loss": hamming,
                        "labeled_count": len(self.labeled_indices),
                    },
                    step=global_epoch,
                )
    def save_results(self):
        results = {
            "config": self._config_to_dict(),
            "history": self.history,
        }

        with open(self.results_path, "w") as f:
            json.dump(results, f, indent=2)
            
    def _save_ckpt(self, tag, epoch, score):
            """Save a state-dict checkpoint of the MAIN model into this run's folder."""
            net = getattr(self.main_model, "model", self.main_model)
            payload = {
                "state_dict": net.state_dict(),
                "cycle": self.cycle,
                "epoch": epoch,
                "score": float(score),
                "labeled_count": len(self.labeled_indices),
                "config": self._config_to_dict(),
            }
            path = os.path.join(self.run_ckpt_dir, f"{tag}.pth")
            torch.save(payload, path)
            return path
    def _load_ckpt(self, tag):
        """Load a state-dict checkpoint saved by _save_ckpt into self.main_model."""
        path = os.path.join(self.run_ckpt_dir, f"{tag}.pth")
        if not os.path.exists(path):
            raise FileNotFoundError(f"No checkpoint at {path}")
        net = getattr(self.main_model, "model", self.main_model)
        payload = torch.load(path, map_location=self.device)
        net.load_state_dict(payload["state_dict"])
        self.logger.info(
            f"Loaded checkpoint '{tag}' (cycle {payload.get('cycle')}, "
            f"epoch {payload.get('epoch')}, score {payload.get('score')})"
        )
        return payload
    
    def _init_results_path(self):
        date_folder = datetime.datetime.now().strftime("%m_%d")
        results_dir = os.path.join(self.config.results_dir, date_folder)
        os.makedirs(results_dir, exist_ok=True)

        time_stamp = datetime.datetime.now().strftime("%H%M")

        self.results_path = os.path.join(
            results_dir,
            f"{self.config.experiment_name}_"
            f"{self.config.dataset_type}_"
            f"{self.config.cold_start_strategy}_"
            f"{self.config.query_strategy}_"
            f"{time_stamp}.json"
        )
        self.logger.info(f"the results will be saved in: {self.results_path}")
        
        # Per-run checkpoint directory, mirroring the results filename
        self.run_ckpt_dir = os.path.join(
            self.config.checkpoint_dir,
            date_folder,
            f"{self.config.experiment_name}_"
            f"{self.config.cold_start_strategy}_"
            f"{self.config.query_strategy}_{time_stamp}"
        )
        os.makedirs(self.run_ckpt_dir, exist_ok=True)
        self.logger.info(f"checkpoints will be saved in: {self.run_ckpt_dir}")
        
    def _config_to_dict(self):
        # works for argparse.Namespace or simple config objects
        return vars(self.config)
    
