"""Addendum E (11 Dec 2026): one shared first labelled set per training pool.

KMeans in the simple_diversity cold start is not bit-exact between processes (multi-threaded sums), so arms that
each compute the set can start from different images. With `initial_set_dir` set, the set is computed once,
stored as <initial_set_dir>/<key>.json, and every later run with the same pool, size and seed loads it.
Loading touches no random number generator, so everything after the first set runs exactly as before.
"""
import hashlib
import json
import os


def pool_names(dataset):
    """File names of the training pool, in dataset order (base names, so paths on other machines match)."""
    names = getattr(dataset, "images", None)
    if names is None:
        names = [s[0] for s in dataset.samples]
    return [os.path.basename(str(n)) for n in names]


def set_key(dataset, config, strategy, n_samples, all_indices):
    h = hashlib.sha1()
    h.update("\n".join(pool_names(dataset)).encode())
    h.update(("|" + ",".join(map(str, all_indices))).encode())
    dtype = getattr(config, "dataset_type", "data")
    seed = getattr(config, "seed", 0)
    return f"{dtype}_{strategy}_n{n_samples}_s{seed}_{h.hexdigest()[:12]}"


def shared_set(dataset, config, strategy, n_samples, all_indices, compute):
    """Return (indices, source). source = {"how": "computed"|"loaded", "file": path, "key": key}."""
    d = os.path.expanduser(str(getattr(config, "initial_set_dir", "") or ""))
    key = set_key(dataset, config, strategy, n_samples, all_indices)
    path = os.path.join(d, key + ".json")
    if os.path.exists(path):
        sel = _load(path, n_samples, all_indices)
        return sel, {"how": "loaded", "file": path, "key": key}
    sel = [int(i) for i in compute(all_indices, n_samples)]
    os.makedirs(d, exist_ok=True)
    rec = {"key": key, "strategy": strategy, "n": n_samples, "seed": getattr(config, "seed", None),
           "dataset_type": getattr(config, "dataset_type", None), "pool_size": len(all_indices),
           "experiment": getattr(config, "experiment_name", ""), "indices": sel}
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(rec, f)
    try:
        os.link(tmp, path)          # atomic: fails if another run wrote it first
        how = "computed"
    except FileExistsError:
        how = "loaded"              # another run won the race: use its set
    finally:
        os.remove(tmp)
    if how == "loaded":
        sel = _load(path, n_samples, all_indices)
    return sel, {"how": how, "file": path, "key": key}


def _load(path, n_samples, all_indices):
    with open(path) as f:
        rec = json.load(f)
    sel = [int(i) for i in rec["indices"]]
    allowed = set(int(i) for i in all_indices)
    if len(sel) != n_samples or len(set(sel)) != len(sel) or not set(sel) <= allowed:
        raise ValueError(f"shared first set {path} does not fit this run "
                         f"(size {len(sel)} vs {n_samples}, or indices outside the pool)")
    return sel
