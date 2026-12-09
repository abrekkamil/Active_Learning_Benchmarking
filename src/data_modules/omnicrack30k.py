import csv
import os
import random

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class OmniCrack30kDataset(Dataset):
    """
    OmniCrack30k (deduplicated against CrackSeg9k), read from a manifest CSV.

    The manifest is the agentic-AL project's `omnicrack30k_9kformat.csv`
    (columns stem, source, split, image_path, mask_path, crack_frac, width, height):
      split = train (14,063) | val (2,355) | test (2,080) | card (398).
    Masks in it are in CrackSeg9k's convention (crack = 255 on 0).

    Revision split (CACAIE, Dec 2026):
      train : manifest 'train' MINUS a seeded set of `val_count` images
      val   : those `val_count` images (the reward / selection set R)
      test  : manifest 'test', untouched until the final reading
    The manifest's own 'val' and 'card' rows are not used.

    `cache_dir` (optional): 256 px copies made once, at <cache_dir>/images/<stem>.png and
    <cache_dir>/masks/<stem>.png; used when present (large photos load much faster).
    """

    def __init__(self, manifest_path, split="train", img_size=256,
                 val_count=100, val_seed=12345, cache_dir="", val_reserve=0):
        assert split in ["train", "val", "test"]
        if not manifest_path or not os.path.exists(manifest_path):
            raise FileNotFoundError(f"OmniCrack30k manifest not found: {manifest_path!r}")
        self.split = split
        self.img_size = img_size
        self.val_count = int(val_count or 0)
        self.val_reserve = int(val_reserve or 0)   # Group B2: pool after max(val_count, val_reserve)
        self.val_seed = val_seed
        self.cache_dir = cache_dir or ""

        with open(manifest_path, newline="") as f:
            rows = list(csv.DictReader(f))

        if split == "test":
            chosen = [r for r in rows if r["split"] == "test"]
        else:
            train_rows = sorted((r for r in rows if r["split"] == "train"),
                                key=lambda r: r["stem"])
            if self.val_count > 0:
                shuffled = train_rows[:]
                random.Random(val_seed).shuffle(shuffled)
                n_val = min(self.val_count, len(shuffled) - 1)
                val_rows = sorted(shuffled[:n_val], key=lambda r: r["stem"])
                n_block = max(n_val, min(self.val_reserve, len(shuffled) - 1))
                pool_rows = sorted(shuffled[n_block:], key=lambda r: r["stem"])
            else:
                val_rows, pool_rows = [], train_rows
            chosen = val_rows if split == "val" else pool_rows
        self.rows = sorted(chosen, key=lambda r: r["stem"])
        self.images = [r["stem"] for r in self.rows]   # names for selection logs

        self.image_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])
        self.mask_transform = transforms.Compose([
            transforms.Resize((img_size, img_size), interpolation=Image.NEAREST),
            transforms.ToTensor(),
        ])
        print(f"[OmniCrack30k] {len(self.rows)} samples for split='{split}' "
              f"(val_count={self.val_count}, val_seed={val_seed}, "
              f"cache={'yes' if self.cache_dir else 'no'})")

    def _paths(self, r):
        if self.cache_dir:
            ci = os.path.join(self.cache_dir, "images", r["stem"] + ".png")
            cm = os.path.join(self.cache_dir, "masks", r["stem"] + ".png")
            if os.path.exists(ci) and os.path.exists(cm):
                return ci, cm
        return r["image_path"], r["mask_path"]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        img_path, mask_path = self._paths(self.rows[idx])
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        image = self.image_transform(image)
        mask = self.mask_transform(mask)
        mask = (mask > 0.5).long()

        mask_onehot = torch.zeros((2, *mask.shape[1:]), dtype=torch.float32)
        mask_onehot[0] = (mask == 0)
        mask_onehot[1] = (mask == 1)
        return image, mask_onehot
