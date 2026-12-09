"""Helpers for the CACAIE revision protocol (Dec 2026).

train_steps: a fixed number of optimiser steps on the labelled set, the same for
every arm, so no method gets more gradient updates because it labels more or
earlier (reviewer R1.4). It reshuffles the labelled set each time it runs out.
"""
import time

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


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
    return {
        "train_loss": float(total_loss / max(done, 1)),
        "training_time": float(time.time() - start),
        "updates": int(done),
    }


def log_test_curve(system, model_wrapper, labeled_count, reward_set_size):
    """Score the test set once for the learning curve (reporting only: nothing in the
    run reads it). Stores test_curve_<metric> lists in system.history."""
    m = model_wrapper.evaluate(system.dataset_test)
    h = system.history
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
