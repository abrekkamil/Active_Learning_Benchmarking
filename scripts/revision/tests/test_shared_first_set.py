"""Addendum E: the shared first labelled set (CPU, seconds). Run: python -m pytest scripts/revision/tests/test_shared_first_set.py"""
import json
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from src.shared_first_set import shared_set, set_key  # noqa: E402


def ds(names):
    return types.SimpleNamespace(images=list(names))


def cfg(d, seed=42):
    return types.SimpleNamespace(initial_set_dir=str(d), dataset_type="deepcrack", seed=seed, experiment_name="t")


def test_compute_then_load(tmp_path):
    calls = []
    def compute(idx, n):
        calls.append(1)
        return [idx[0], idx[3], idx[5]]
    d, c = ds([f"img{i}.png" for i in range(10)]), cfg(tmp_path)
    s1, src1 = shared_set(d, c, "simple_diversity", 3, list(range(10)), compute)
    s2, src2 = shared_set(d, c, "simple_diversity", 3, list(range(10)), lambda i, n: [9, 8, 7])
    assert s1 == s2 == [0, 3, 5] and len(calls) == 1
    assert src1["how"] == "computed" and src2["how"] == "loaded" and src1["file"] == src2["file"]
    assert not [p for p in os.listdir(tmp_path) if ".tmp." in p]


def test_race_first_writer_wins(tmp_path):
    d, c = ds([f"img{i}.png" for i in range(10)]), cfg(tmp_path)
    key = set_key(d, c, "simple_diversity", 3, list(range(10)))
    def compute(idx, n):   # another run writes its set while this one computes
        with open(tmp_path / f"{key}.json", "w") as f:
            json.dump({"indices": [1, 2, 4]}, f)
        return [0, 3, 5]
    s, src = shared_set(d, c, "simple_diversity", 3, list(range(10)), compute)
    assert s == [1, 2, 4] and src["how"] == "loaded"


def test_different_pool_seed_or_size_never_share(tmp_path):
    a = ds([f"img{i}.png" for i in range(10)])
    b = ds([f"img{i}.png" for i in range(1, 11)])
    k = lambda d, c, n=3: set_key(d, c, "simple_diversity", n, list(range(10)))
    assert len({k(a, cfg(tmp_path)), k(b, cfg(tmp_path)), k(a, cfg(tmp_path, 123)), k(a, cfg(tmp_path), 4)}) == 4


def test_paths_on_other_machines_share(tmp_path):
    a = types.SimpleNamespace(samples=[(f"/home3/x/train/img{i}.png", "m") for i in range(5)])
    b = types.SimpleNamespace(samples=[(f"/nobackup/y/train/img{i}.png", "m") for i in range(5)])
    assert set_key(a, cfg(tmp_path), "simple_diversity", 2, list(range(5))) == \
        set_key(b, cfg(tmp_path), "simple_diversity", 2, list(range(5)))


def test_bad_file_is_refused(tmp_path):
    d, c = ds([f"img{i}.png" for i in range(10)]), cfg(tmp_path)
    key = set_key(d, c, "simple_diversity", 3, list(range(10)))
    with open(tmp_path / f"{key}.json", "w") as f:
        json.dump({"indices": [1, 2, 99]}, f)
    with pytest.raises(ValueError):
        shared_set(d, c, "simple_diversity", 3, list(range(10)), lambda i, n: [0, 1, 2])
