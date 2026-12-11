import yaml
import dataclasses
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


@dataclass
class ActiveLearningConfig:
    """Configuration for active learning experiments."""
    experiment_name: str = "experiment_1"
    # =====================
    # Dataset
    # =====================
    dataset: str = "coco"
    data_dir: str = "/path/to/dataset"
    
    dataset_type: str = "deepcrack"
    num_classes: int = 2
    img_size: int = 256

    # =====================
    # Active Learning
    # =====================
    initial_labeled: float = 0.1
    query_size: int = 5
    al_cycles: int = 5
    epochs_per_cycle: int = 15
    initial_training_epoch: int = 3

    skip_cold_start: bool = False   
    cold_start_strategy: str = "random"
    query_strategy: str = "uncertainty"
    # =====================
    # Damage-Aware Adaptive Batch Acquisition
    # Quick DeepCrack test
    # =====================
    da_candidate_pool: int = 256
    da_score_batch: int = 8
    da_topk_fraction: float = 0.10
    da_prefilter_uncertain: bool = True
    da_mmr_lambda: float = 0.45
    # =====================
    # RL Reward
    # =====================
    reward_mode: str = "f1"          # "f1" | "damage"
    reward_recall_w: float = 0.4
    reward_eff_lambda: float = 0.5
    reward_rare_lambda: float = 0.5
    reward_scale: float = 10.0
    reward_stage_alpha: float = 0.5
    # =====================
    # Task / Model
    # =====================
    pool: bool = False
    val_source: str = "train"
    val_fraction: float = 0.2
    val_seed: int = 12345
    # =====================
    # Task / Model
    # =====================
    model_name: str = "unet"  # resnet | unet | resnet50_multilabel | deeplabv3 | segformer | maskrcnn | yolo
    task: str = "segmentation"  # segmentation | detection | instance_segmentation | multilabel_classification
    use_cuda: bool = True

    batch_size: int = 8
    lr: float = 1e-3
    momentum: float = 0.9
    weight_decay: float = 1e-4
    lr_steps: List[int] = field(default_factory=lambda: [30, 50])

    unet_norm: str = "bn"        

    convnext_variant: str = "tiny"  # tiny | small | base | large
    convnext_decoder_channels: int = 256
    convnext_dropout: float = 0.1
    convnext_fpn_channels: int = 128
    convnext_lr: float = 6e-5              # AdamW backbone lr; do NOT reuse config.lr
    convnext_head_lr_mult: float = 10.0    # decoder lr = convnext_lr * this
    crack_class_weight: float = 0.0        # 0 = off; e.g. 5.0 to upweight crack class
    ignore_index: int = -100
    # =====================
    # Multi-label Classification (OPTIONAL)
    # =====================
    cls_threshold: float = 0.5   # sigmoid threshold for binary prediction
    pretrained: bool = True       # use ImageNet weights for classification backbone
    # =====================
    # RL Active Learning (OPTIONAL)
    # =====================
    use_rl: bool = False         
    policy_lr: float = 1e-4
    policy_hidden: int = 256
    policy_temp: float = 1.0
    entropy_beta: float = 0.01

    al_budget: int = 5
    candidate_pool: int = 256

    oracle_epochs: int = 5
    cycle_epochs: int = 5

    feature_batch: int = 64
    state_batch: int = 32

    policy_temp_start: float = 1.5
    policy_temp_end: float = 0.7
    candidate_ratio: float = 0.4

    budget_options: List[int] = field(default_factory=lambda: [8, 16, 24])
    cost_lambda: float = 0.001

    dynamic_query_size: bool = False
    dyn_scale_min: float = 0.5
    dyn_scale_max: float = 1.5
    match_static_budget: bool = False
    total_label_cap: Optional[int] = None
    # =====================
    # CACAIE revision protocol (Dec 2026). Every default reproduces the
    # old behaviour; the revision configs switch them on.
    # =====================
    val_count: int = 0               # >0: reward/selection set R = this many images
                                     #     taken from train/ with val_seed (overrides val_fraction)
    steps_per_cycle: int = 0         # >0: fixed optimiser steps per AL cycle, same for every arm
    warmup_steps: int = 0            # >0: fixed steps for the initial training (cycle 0)
    ckpt_rule: str = "best_overall"  # "best_overall" (old: best on R over the whole run)
                                     # | "last" (the model at the end of each cycle; R picks nothing)
    eval_test_each_cycle: bool = False  # score test once per cycle for the curves (reporting only)
    save_cycle_ckpts: bool = False   # keep a checkpoint per cycle (for later inference-only analyses)
    rl_selector: str = "policy"      # "policy" | "random_in_candidates" (RL entropy filter, then uniform pick) | "groupc"
    budget_schedule: Optional[List[int]] = None  # per-cycle budgets replacing the policy's budget
    schedule_source: str = ""        # where budget_schedule came from (record only)
    groupc_dir: str = ""             # Group C stage 3: folder with frozen pi_B.pt, pi_S.pt (rl_selector: groupc)
    groupc_budget: str = "learned"   # "learned" (pi_B: budget and stop) | "even"
    groupc_choice: str = "learned"   # "learned" (pi_S) | "random" (uniform in the shortlist)
    groupc_act: str = "sample"       # "sample" | "greedy" (Group C addendum B)
    manifest_path: str = ""          # OmniCrack30k: CSV manifest (stem,source,split,image_path,mask_path,...)
    image_cache_dir: str = ""        # OmniCrack30k: optional folder of 256 px copies (<split>/<stem>.png)
    bn_recompute: bool = False       # addendum B: recompute BatchNorm stats on the labelled set after each cycle
    save_test_per_image: bool = False  # Group B: per-image [tp, fp, fn] on test at every curve point
    val_reserve: int = 0             # Group B2: pool starts after max(val_count, val_reserve) of the R shuffle
    initial_set_dir: str = ""        # addendum E: share the simple_diversity first set per training pool

    # =====================
    # Logging / Repro
    # =====================
    seed: int = 42
    num_workers: int = 4

    use_wandb: bool = False
    wandb_project: str = "AL_benchmark"
    print_freq: int = 100

    checkpoint_dir: str = "results/checkpoints"
    results_dir: str = "results"

    # =====================
    # Utils
    # =====================
    @classmethod
    def from_yaml(cls, yaml_path: str):
        with open(yaml_path, "r") as f:
            config_dict = yaml.safe_load(f) or {}
        valid = {f.name for f in dataclasses.fields(cls)}
        unknown = set(config_dict) - valid
        if unknown:
            print(f"[config] WARNING ignoring unknown keys: {sorted(unknown)}")
        return cls(**{k: v for k, v in config_dict.items() if k in valid})

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}
