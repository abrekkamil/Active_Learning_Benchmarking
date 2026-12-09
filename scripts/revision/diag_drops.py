#!/usr/bin/env python3
"""Diagnose one-cycle F1 drops (revision/2026-12-09_drops_diagnosis.md). Exploratory.

Runs the normal (non-RL) system from a config. Training follows src/revision_protocol.train_steps
exactly; this script only adds read-only measurements, with the RNG state saved and restored
around each, so selection and training follow the normal path. Writes <out> after every cycle.
"""
import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn, update_bn

LAST_K = 10
EMA_DECAY = 0.9


def rng_get():
    s = dict(py=random.getstate(), np=np.random.get_state(), t=torch.get_rng_state())
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def rng_set(s):
    random.setstate(s["py"]); np.random.set_state(s["np"]); torch.set_rng_state(s["t"])
    if "cuda" in s:
        torch.cuda.set_rng_state_all(s["cuda"])


def short(m):
    return {k: round(float(m[k]), 4) for k in ("f1", "precision", "recall") if k in m}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from config.config import ActiveLearningConfig
    from src.active_learning import ActiveLearningSystem
    cfg = ActiveLearningConfig.from_yaml(a.config)
    assert not getattr(cfg, "use_rl", False), "diag only for the non-RL system"
    records = []

    def measure(fn):
        st = rng_get()
        try:
            return fn()
        finally:
            rng_set(st)

    class Diag(ActiveLearningSystem):
        ema = None

        def _eval_with(self, net, ds):
            w = copy.copy(self.model)
            w.model = net
            return w.evaluate(ds)

        def _train_steps_diag(self, dataset, n_steps):
            wrap, cfg_ = self.model, self.config
            net = wrap.model
            if Diag.ema is None:
                Diag.ema = AveragedModel(net, multi_avg_fn=get_ema_multi_avg_fn(EMA_DECAY), use_buffers=True)
            net.train()
            loader = DataLoader(dataset, batch_size=getattr(cfg_, "batch_size", 8), shuffle=True,
                                num_workers=getattr(cfg_, "num_workers", 2), pin_memory=True, drop_last=False)
            start = time.time()
            done, total = 0, 0.0
            steps = []
            while done < n_steps:
                for images, masks in loader:
                    images = images.to(wrap.device); masks = masks.to(wrap.device)
                    if masks.dim() == 4:
                        masks = masks.argmax(dim=1)
                    wrap.optimizer.zero_grad(set_to_none=True)
                    loss = wrap.criterion(net(images), masks)
                    loss.backward()
                    wrap.optimizer.step()
                    total += loss.item(); done += 1
                    Diag.ema.update_parameters(net)
                    if done > n_steps - LAST_K:
                        def per_step():
                            r = short(wrap.evaluate(self.dataset_val))
                            t = short(wrap.evaluate(self.dataset_test))
                            net.train()
                            return dict(step=done, batch=int(images.shape[0]), loss=round(loss.item(), 4), R=r, test=t)
                        steps.append(measure(per_step))
                    if done >= n_steps:
                        break
            return {"train_loss": float(total / max(done, 1)), "training_time": float(time.time() - start),
                    "updates": int(done)}, steps

        def _train_fixed_steps(self, n_steps):
            labeled = self.get_labeled_dataset()
            t0 = time.time()
            train_metrics, steps = self._train_steps_diag(labeled, n_steps)
            eval_metrics = self.model.evaluate(self.dataset_val)
            self._log_metrics(epoch=0, train_time=time.time() - t0,
                              train_metrics=train_metrics, eval_metrics=eval_metrics)
            self.history.setdefault("updates", []).append(train_metrics["updates"])
            self.history["updates_total"] = int(sum(self.history["updates"]))
            score = self.get_primary_metric(self.config.task, eval_metrics)
            self._end_of_cycle(score)

            def extra():
                ema_net = Diag.ema.module
                out = dict(ema_R=short(self._eval_with(ema_net, self.dataset_val)),
                           ema_test=short(self._eval_with(ema_net, self.dataset_test)))
                bn_net = copy.deepcopy(self.model.model)
                ld = DataLoader(labeled, batch_size=getattr(self.config, "batch_size", 8), shuffle=False,
                                num_workers=getattr(self.config, "num_workers", 2))
                update_bn(ld, bn_net, device=self.model.device)
                out.update(bnfix_R=short(self._eval_with(bn_net, self.dataset_val)),
                           bnfix_test=short(self._eval_with(bn_net, self.dataset_test)))
                del bn_net
                return out
            ex = measure(extra)
            bs = getattr(self.config, "batch_size", 8)
            rec = dict(cycle=int(self.cycle), labelled=len(self.labeled_indices), n_steps=int(n_steps),
                       last_batch_of_epoch=len(labeled) % bs or bs, reported_R=short(eval_metrics),
                       reported_test=short(self._last_test_metrics) if self._last_test_metrics else None,
                       last_steps=steps, **ex)
            records.append(rec)
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            json.dump(dict(config=a.config, last_k=LAST_K, ema_decay=EMA_DECAY, cycles=records),
                      open(a.out, "w"), indent=1)
            print(f"DIAG cycle {rec['cycle']} | reported test F1 {rec['reported_test']['f1']:.3f} | "
                  f"last-{LAST_K} test F1 {min(s['test']['f1'] for s in steps):.3f}-"
                  f"{max(s['test']['f1'] for s in steps):.3f} | EMA {ex['ema_test']['f1']:.3f} | "
                  f"BN-fix {ex['bnfix_test']['f1']:.3f}", flush=True)
            self.cycle += 1
            self.save_results()
            return [eval_metrics]

    Diag(cfg).run()


if __name__ == "__main__":
    sys.exit(main())
