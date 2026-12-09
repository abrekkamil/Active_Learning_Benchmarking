"""CPU check for addendum B (tiny net, seconds). Run: python -I scripts/revision/tests/test_bn_recompute.py
1. weights after train_steps are identical with and without bn_recompute;
2. RNG states after train_steps are identical (so later shuffles/picks are unchanged);
3. running stats change and equal a fresh cumulative average over the data;
4. bn_recompute_time is returned only when the flag is on."""
import copy, os, random, sys, types
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import numpy as np, torch, torch.nn as nn
from torch.utils.data import TensorDataset
import importlib.util
spec = importlib.util.spec_from_file_location("rp", "src/revision_protocol.py")
rp = importlib.util.module_from_spec(spec); spec.loader.exec_module(rp)

torch.set_num_threads(1)
def make():
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(), nn.Conv2d(8, 2, 1))
    w = types.SimpleNamespace(model=net, device=torch.device("cpu"),
                              optimizer=torch.optim.Adam(net.parameters(), 1e-2),
                              criterion=nn.CrossEntropyLoss())
    return w
g = torch.Generator().manual_seed(1)
ds = TensorDataset(torch.randn(21, 3, 16, 16, generator=g) * 3 + 1, torch.randint(0, 2, (21, 16, 16), generator=g))
def run(flag):
    random.seed(5); np.random.seed(5); torch.manual_seed(5)
    w = make()
    cfg = types.SimpleNamespace(batch_size=4, num_workers=0, bn_recompute=flag)
    out = rp.train_steps(w, ds, 13, cfg)
    return w, out, (random.random(), float(np.random.rand()), float(torch.rand(1)))
a, oa, ra = run(False); b, ob, rb = run(True)
pa = {k: v for k, v in a.model.state_dict().items() if "running" not in k and "num_batches" not in k}
pb = {k: v for k, v in b.model.state_dict().items() if "running" not in k and "num_batches" not in k}
assert all(torch.equal(pa[k], pb[k]) for k in pa), "weights differ"
assert ra == rb, f"RNG differs {ra} {rb}"
bn_a, bn_b = a.model[1], b.model[1]
assert not torch.allclose(bn_a.running_mean, bn_b.running_mean), "stats unchanged"
# reference: cumulative average of per-batch means of BN input over the data
with torch.no_grad():
    x = torch.cat([b.model[0](ds.tensors[0][i:i+4]) for i in range(0, 21, 4)])
    # update_bn averages batch means weighted equally per batch (momentum=None -> cumulative)
    means = torch.stack([b.model[0](ds.tensors[0][i:i+4]).mean((0, 2, 3)) for i in range(0, 21, 4)]).mean(0)
assert torch.allclose(bn_b.running_mean, means, atol=1e-5), (bn_b.running_mean, means)
assert "bn_recompute_time" not in oa and "bn_recompute_time" in ob
assert b.model.training is True
print("ok: weights equal, RNG equal, stats recomputed (cumulative), time logged",
      round(ob["bn_recompute_time"], 4))
