"""Helpers for the CACAIE revision protocol (Dec 2026).

train_steps: a fixed number of optimiser steps on the labelled set, the same for
every arm, so no method gets more gradient updates because it labels more or
earlier (reviewer R1.4). It reshuffles the labelled set each time it runs out.
"""
import random
import time

import numpy as np
import torch
from torch.optim.swa_utils import update_bn
from torch.utils.data import DataLoader
from tqdm import tqdm


def recompute_bn(net, dataset, config, device):
    """Addendum B (2026-12-09): reset and recompute BatchNorm running statistics on
    `dataset` (cumulative average). All random-number states are restored afterwards,
    so training, shuffles and picks are unchanged; only the stored statistics differ.
    Returns the seconds spent (0.0 if the net has no BatchNorm)."""
    if not any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in net.modules()):
        return 0.0
    t0 = time.time()
    st = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
          torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    was_training = net.training
    loader = DataLoader(dataset, batch_size=getattr(config, "batch_size", 8), shuffle=False,
                        num_workers=getattr(config, "num_workers", 2), pin_memory=True)
    update_bn(loader, net, device=device)
    net.train(was_training)
    random.setstate(st[0]); np.random.set_state(st[1]); torch.set_rng_state(st[2])
    if st[3] is not None:
        torch.cuda.set_rng_state_all(st[3])
    return float(time.time() - t0)


def train_steps(model_wrapper, dataset, n_steps, config, desc="steps"):
    """Run exactly `n_steps` optimiser steps of `model_wrapper` (a UNetModel-like
    wrapper with .model, .optimizer, .criterion, .device) on `dataset`.

    Returns {"train_loss": mean loss, "training_time": s, "updates": n_steps}.
    """
    net = model_wrapper.model
    net.train()
    loader = DataLoader(
        dataset,
        batch_size=getattr(config, "batch_size", 8),
        shuffle=True,
        num_workers=getattr(config, "num_workers", 2),
        pin_memory=True,
        drop_last=False,
    )
    if len(loader) == 0:
        raise ValueError("train_steps: empty labelled set")

    start = time.time()
    done, total_loss = 0, 0.0
    pbar = tqdm(total=n_steps, desc=desc, leave=False)
    while done < n_steps:
        for images, masks in loader:
            images = images.to(model_wrapper.device)
            masks = masks.to(model_wrapper.device)
            if masks.dim() == 4:
                masks = masks.argmax(dim=1)
            model_wrapper.optimizer.zero_grad(set_to_none=True)
            logits = net(images)
            loss = model_wrapper.criterion(logits, masks)
            loss.backward()
            model_wrapper.optimizer.step()
            total_loss += loss.item()
            done += 1
            pbar.update(1)
            if done >= n_steps:
                break
    pbar.close()
    out = {
        "train_loss": float(total_loss / max(done, 1)),
        "training_time": float(time.time() - start),
        "updates": int(done),
    }
    if getattr(config, "bn_recompute", False):
        out["bn_recompute_time"] = recompute_bn(net, dataset, config, model_wrapper.device)
    return out


def log_test_curve(system, model_wrapper, labeled_count, reward_set_size):
    """Score the test set once for the learning curve (reporting only: nothing in the
    run reads it). Stores test_curve_<metric> lists in system.history."""
    if getattr(system.config, "save_test_per_image", False):
        m = model_wrapper.evaluate(system.dataset_test, per_image=True)
    else:
        m = model_wrapper.evaluate(system.dataset_test)
    h = system.history
    if "host" not in h:   # Group B: where the run ran (V8 also reads results_dir)
        import socket
        h["host"] = socket.gethostname()
        h["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    pi = m.pop("per_image_counts", None)   # Group B: per-image [tp, fp, fn] on test, every cycle
    if pi is not None:
        h.setdefault("test_curve_per_image", []).append(pi)
    h.setdefault("test_curve_cycle", []).append(int(system.cycle))
    h.setdefault("test_curve_labeled", []).append(int(labeled_count))
    h.setdefault("test_curve_labeled_incl_R", []).append(int(labeled_count + reward_set_size))
    for k, v in m.items():
        if isinstance(v, (int, float)):
            h.setdefault(f"test_curve_{k}", []).append(float(v))
    system.logger.info(
        "TEST CURVE | cycle {} | labelled {} (+R {}) | F1 {:.4f} | mIoU {:.4f}".format(
            system.cycle, labeled_count, reward_set_size,
            float(m.get("f1", 0.0)), float(m.get("mean_iou", 0.0))))
    return m


def embed(model_wrapper, dataset, config):
    """Mean-pooled U-Net bottleneck features of every image in `dataset`, in order (eval mode,
    no gradients). Used by the core-set arm (Group B3)."""
    net = model_wrapper.model
    was_training = net.training
    net.eval()
    loader = DataLoader(dataset, batch_size=getattr(config, "batch_size", 8), shuffle=False,
                        num_workers=getattr(config, "num_workers", 2), pin_memory=True)
    out = []
    with torch.no_grad():
        for images, _ in loader:
            out.append(net.get_bottleneck_features(images.to(model_wrapper.device)).float())
    net.train(was_training)
    return torch.cat(out)


def kcenter_greedy(pool_feats, labelled_feats, k, chunk=4096):
    """Core-set selection (Sener & Savarese 2018, k-centre greedy): repeatedly pick the pool point
    farthest (Euclidean) from everything labelled or already picked. Deterministic (ties: lowest
    index). Returns (picked pool positions, their distance at the time they were picked)."""
    k = min(int(k), pool_feats.shape[0])
    if labelled_feats.shape[0] > 0:
        d = torch.full((pool_feats.shape[0],), float("inf"), device=pool_feats.device)
        for i in range(0, labelled_feats.shape[0], chunk):
            d = torch.minimum(d, torch.cdist(pool_feats, labelled_feats[i:i + chunk]).min(dim=1).values)
    else:
        d = torch.full((pool_feats.shape[0],), float("inf"), device=pool_feats.device)
    picked, dist = [], []
    for _ in range(k):
        j = int(torch.argmax(d))
        picked.append(j); dist.append(float(d[j]))
        d = torch.minimum(d, torch.cdist(pool_feats, pool_feats[j:j + 1]).squeeze(1))
        d[j] = -1.0
    return picked, dist
