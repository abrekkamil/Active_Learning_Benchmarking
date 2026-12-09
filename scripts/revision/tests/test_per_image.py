"""CPU check (seconds): UNetModel.evaluate(per_image=True) returns one [tp, fp, fn] per image,
pooled counts reproduce the crack F1, and the default call is unchanged; log_test_curve stores
them only when save_test_per_image is on. Run with the MedCAL env: python -I scripts/revision/tests/test_per_image.py"""
import os, sys, types, logging
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
import torch
from torch.utils.data import TensorDataset
torch.set_num_threads(1)
from config.config import ActiveLearningConfig
from src.models.unet_model import UNetModel
from src.revision_protocol import log_test_curve
cfg = ActiveLearningConfig(); cfg.num_workers = 0; cfg.lr = 1e-3
torch.manual_seed(0)
m = UNetModel(2, torch.device("cpu"), cfg)
g = torch.Generator().manual_seed(1)
ds = TensorDataset(torch.rand(5, 3, 64, 64, generator=g), (torch.rand(5, 64, 64, generator=g) > 0.8).long())
class Noisy(torch.nn.Module):   # stand-in net with non-trivial predictions (about half crack)
    def forward(self, x):
        return torch.stack([x[:, 0], x[:, 1]], 1)
m.model = Noisy()
a = m.evaluate(ds); b = m.evaluate(ds, per_image=True)
assert b["f1"] > 0.05, b["f1"]
assert "per_image_counts" not in a and len(b["per_image_counts"]) == 5
tp, fp, fn = (sum(x[k] for x in b["per_image_counts"]) for k in range(3))
f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
assert abs(f1 - b["f1"]) < 1e-6 and abs(a["f1"] - b["f1"]) < 1e-9, (f1, a["f1"], b["f1"])
for flag in (False, True):
    sysm = types.SimpleNamespace(config=types.SimpleNamespace(save_test_per_image=flag), dataset_test=ds,
                                 history={}, cycle=3, logger=logging.getLogger("t"))
    out = log_test_curve(sysm, m, 10, 2)
    assert "per_image_counts" not in out
    assert ("test_curve_per_image" in sysm.history) == flag
print("ok: per-image counts pool to F1", round(f1, 4), "; default unchanged; stored only when on")
