"""CPU check (seconds): kcenter_greedy matches a brute-force k-centre greedy, is deterministic,
never picks twice, and works with no labelled points; embed returns one 1024-d row per image."""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
import torch
from torch.utils.data import TensorDataset
torch.set_num_threads(1)
from src.revision_protocol import kcenter_greedy, embed
g = torch.Generator().manual_seed(0)
P, L = torch.randn(300, 16, generator=g), torch.randn(20, 16, generator=g)
def brute(P, L, k):
    cov = [L[i] for i in range(len(L))]; out = []
    for _ in range(k):
        best, bj = -1, None
        for j in range(len(P)):
            if j in out: continue
            dj = min(float((P[j] - c).norm()) for c in cov) if cov else float("inf")
            if dj > best: best, bj = dj, j
        out.append(bj); cov.append(P[bj])
    return out
a, da = kcenter_greedy(P, L, 12, chunk=7)
assert a == brute(P, L, 12), (a, brute(P, L, 12))
assert a == kcenter_greedy(P, L, 12)[0] and len(set(a)) == 12 and all(x >= y for x, y in zip(da, da[1:]))
b, _ = kcenter_greedy(P, L[:0], 5); assert len(set(b)) == 5 and b[0] == 0
from config.config import ActiveLearningConfig
from src.models.unet_model import UNetModel
cfg = ActiveLearningConfig(); cfg.num_workers = 0; cfg.batch_size = 3
m = UNetModel(2, torch.device("cpu"), cfg)
ds = TensorDataset(torch.rand(7, 3, 64, 64, generator=g), torch.zeros(7, 64, 64, dtype=torch.long))
f = embed(m, ds, cfg); assert f.shape == (7, 1024) and m.model.training
print("ok: k-centre greedy = brute force, deterministic, distances non-increasing; embed", tuple(f.shape))
