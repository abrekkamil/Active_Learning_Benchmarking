"""Group C simulator checks (V10: the gradient uses the log-probability of the action taken)."""
import itertools
import math
import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from src.groupc import sim  # noqa: E402


def test_pl_sums_to_one():
    s = torch.tensor([0.3, -1.0, 2.0, 0.5])
    tot = sum(math.exp(sim.pl_logprob(s, list(o)).item()) for o in itertools.permutations(range(4), 2))
    assert abs(tot - 1) < 1e-5


def test_budget_gradient_depends_on_action():
    torch.manual_seed(0)
    pb = sim.PolicyB()
    s = torch.randn(8)
    grads = []
    for a in (0, 3):
        pb.zero_grad()
        torch.log_softmax(pb(s), -1)[a].backward()
        grads.append(torch.cat([p.grad.flatten() for p in pb.parameters()]).clone())
    assert not torch.allclose(grads[0], grads[1])


def test_choice_gradient_depends_on_order():
    torch.manual_seed(0)
    ps = sim.PolicyS()
    f = torch.randn(6, 5)
    grads = []
    for o in ([0, 1], [4, 5]):
        ps.zero_grad()
        sim.pl_logprob(ps(f), o).backward()
        grads.append(torch.cat([p.grad.flatten() for p in ps.parameters()]).clone())
    assert not torch.allclose(grads[0], grads[1])


def fake_data(n=60, r=10):
    g = torch.Generator().manual_seed(1)
    x = torch.rand(n, 3, 64, 64, generator=g)
    y = (x[:, 0] > 0.9).to(torch.uint8)
    return dict(pool_x=x.half(), pool_y=y, r_x=x[:r].half(), r_y=y[:r])


CFG = dict(subpool=50, init_frac=0.2, b0_frac=0.06, width=4, warmup=2, steps=2, lam=0.1)


def test_episode_and_update_run():
    d = fake_data()
    L = sim.Learner()
    recs = [sim.episode(d, L.pb, L.ps, CFG, seed=s, mode="BS") for s in range(3)]
    for r in recs:
        assert r["used"] == sum(r["k"]) <= 8 * r["b0"]
        assert len(r["r"]) == len(r["aB"]) == len(r["k"])
    before = [p.detach().clone() for p in L.pb.parameters()]
    L.update(recs)
    assert any(not torch.equal(a, b) for a, b in zip(before, L.pb.parameters()))


def test_even_random_uses_full_budget():
    d = fake_data()
    L = sim.Learner()
    r = sim.episode(d, L.pb, L.ps, CFG, seed=5, mode="EF")
    assert r["k"] == [r["b0"]] * 8 and r["used"] == 8 * r["b0"]


def test_episode_is_reproducible():
    d = fake_data()
    L = sim.Learner()
    a = sim.episode(d, L.pb, L.ps, CFG, seed=7, mode="BS")
    b = sim.episode(d, L.pb, L.ps, CFG, seed=7, mode="BS")
    assert a["aB"] == b["aB"] and a["ordS"] == b["ordS"] and a["f1R"] == b["f1R"]


def test_default_act_is_sample():
    """Addendum B: the default must reproduce the stage 2 behaviour exactly."""
    d = fake_data()
    L = sim.Learner()
    a = sim.episode(d, L.pb, L.ps, CFG, seed=11, mode="BS")
    b = sim.episode(d, L.pb, L.ps, CFG, seed=11, mode="BS", act="sample")
    assert a["aB"] == b["aB"] and a["ordS"] == b["ordS"] and a["f1R"] == b["f1R"]


def test_greedy_takes_argmax_and_topk():
    d = fake_data()
    torch.manual_seed(3)
    L = sim.Learner()
    r = sim.episode(d, L.pb, L.ps, CFG, seed=12, mode="BS", act="greedy")
    for sB, a, fS, o in zip(r["sB"], r["aB"], r["sS"], r["ordS"]):
        with torch.no_grad():
            assert a == int(torch.softmax(L.pb(sB), -1).argmax())
            if fS is not None:
                assert o == torch.topk(L.ps(fS), len(o)).indices.tolist()
    r2 = sim.episode(d, L.pb, L.ps, CFG, seed=12, mode="BS", act="greedy")
    assert r["aB"] == r2["aB"] and r["f1R"] == r2["f1R"]
