"""CPU check (no images read): Group B2 R sizes. For DeepCrack (R 25, 50 with val_reserve 50) and
OmniCrack30k (R 25/50/100/200 with val_reserve 200): R sets are nested, the pool and the test set are
identical across sizes, and nothing is in two parts. Without val_reserve the default split is
unchanged (R = Group A's R). CrackSeg9k is checked from its folders."""
import os, sys, types
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
import yaml
from src.data_modules.factory import load_dataset
def names(ds):
    if hasattr(ds, "images") and isinstance(ds.images, list): return list(ds.images)
    return [p[0] for p in ds.samples]
def split(base, k, reserve):
    c = types.SimpleNamespace(**base); c.val_count = k; c.val_reserve = reserve
    return {s: names(load_dataset(c, s)) for s in ("train", "val", "test")}
for name, sizes, reserve in (("deepcrack", (25, 50), 50), ("omnicrack30k", (25, 50, 100, 200), 200)):
    base = yaml.safe_load(open(f"config/revision/rv_{name}_random_s42.yaml"))
    default = split(base, base["val_count"], 0)
    parts = {k: split(base, k, reserve) for k in sizes}
    pools = {tuple(sorted(p["train"])) for p in parts.values()}
    tests = {tuple(sorted(p["test"])) for p in parts.values()}
    assert len(pools) == 1 and len(tests) == 1, name
    for a, b in zip(sizes, sizes[1:]):
        assert set(parts[a]["val"]) < set(parts[b]["val"]), (name, a, b)
    for k, p in parts.items():
        assert len(p["val"]) == k and not (set(p["val"]) & set(p["train"]))
        if name != "deepcrack":   # DeepCrack's test/ is another folder: same names there are other files
            assert not (set(p["val"]) & set(p["test"]))
    assert set(default["val"]) == set(parts[base["val_count"]]["val"])
    print(f"ok {name}: R {sizes} nested, pool {len(parts[sizes[0]]['train'])} fixed "
          f"(default pool {len(default['train'])}), test {len(parts[sizes[0]]['test'])}")
D = os.path.expanduser("~/Datasets/crackseg9k_photosplit_20261209")
cs = {k: {s: set(os.listdir(f"{D}_R{k}/{s}/images")) for s in ("train", "val", "test")} for k in (25, 50, 100, 200)}
assert len({frozenset(v["train"]) for v in cs.values()}) == 1 and len({frozenset(v["test"]) for v in cs.values()}) == 1
assert cs[25]["val"] < cs[50]["val"] < cs[100]["val"] < cs[200]["val"]
assert all(not (v["val"] & v["train"]) and not (v["val"] & v["test"]) for v in cs.values())
print(f"ok crackseg9k_pg: R 25/50/100/200 nested, pool {len(cs[25]['train'])} fixed, test {len(cs[25]['test'])}")
