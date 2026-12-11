"""Group C stage 3: the frozen policies inside the real AL loop (rl_selector: groupc).

Config keys: groupc_dir (folder with pi_B.pt, pi_S.pt), groupc_budget ("learned" | "even"),
groupc_choice ("learned" | "random"), groupc_act ("sample" | "greedy"; addendum B: greedy = pi_B argmax,
pi_S top-k without noise). The shortlist is the loop's own (oracle entropy, candidate_ratio), as Group B.
The policies' inputs are computed from the current model, as in the simulator (addendum A1, A2).
Nothing here is trained: the policies are frozen.
"""
import os

import torch
from torch.utils.data import DataLoader

from . import sim


@torch.no_grad()
def _stats(al, items):
    from ..rl_active_learning import MixedDataset, _ensure_rgb, universal_collate  # noqa: avoid import cycle
    ds = MixedDataset(al.dataset_train, al.dataset_pool, items)
    loader = DataLoader(ds, batch_size=al.config.batch_size, shuffle=False,
                        num_workers=al.config.num_workers, collate_fn=universal_collate)
    net = al.main_model.model
    was = net.training
    net.eval()
    rows, fts = [], []
    for images, _ in loader:
        x = torch.stack([_ensure_rgb(i) for i in images]).to(al.device)
        p = net(x).softmax(1)
        ent = -(p * torch.log(p + 1e-8)).sum(1).mean((1, 2))
        conf = p.max(1).values.mean((1, 2))
        top2 = p.topk(2, dim=1).values
        marg = (top2[:, 0] - top2[:, 1]).mean((1, 2))
        crack = (p.argmax(1) == 1).float().mean((1, 2))
        rows.append(torch.stack([ent, 1 - conf, 1 - marg, crack], 1).cpu())
        fts.append(torch.nn.functional.normalize(net.get_bottleneck_features(x), dim=1).cpu())
    net.train(was)
    return torch.cat(rows), torch.cat(fts)


def query(al, candidate_pool):
    c = al.config
    h = al.history
    if not hasattr(al, "_gc"):
        d = os.path.expanduser(c.groupc_dir)
        pb, ps = sim.PolicyB(), sim.PolicyS()
        pb.load_state_dict(torch.load(os.path.join(d, "pi_B.pt"), map_location="cpu"))
        ps.load_state_dict(torch.load(os.path.join(d, "pi_S.pt"), map_location="cpu"))
        pb.eval(); ps.eval()
        qs = c.query_size
        b0 = max(1, int(qs * al.total_samples) if qs <= 1 else int(qs))
        al._gc = dict(pb=pb, ps=ps, b0=b0, cap=sim.N_CYCLES * b0, used=0, stopped=False,
                      f1=[float(al.prev_score)])
        h["groupc"] = dict(dir=c.groupc_dir, budget=c.groupc_budget, choice=c.groupc_choice,
                           act=getattr(c, "groupc_act", "sample"), b0=b0,
                           cap=sim.N_CYCLES * b0, lam=0.1, cycles=[])
    g = al._gc
    if len(g["f1"]) < al.cycle:                     # F1 on R after the last cycle's training
        g["f1"].append(float(al.prev_score))
    gen = torch.Generator().manual_seed(int(c.seed) * 1000 + int(al.cycle) + 17)
    rec = dict(cycle=int(al.cycle))
    if g["stopped"] or g["used"] >= g["cap"]:
        rec.update(action="stopped" if g["stopped"] else "budget used", k=0)
        h["groupc"]["cycles"].append(rec)
        h.setdefault("cycle_budget", []).append(0)
        return [], None, None, 0
    stats, fts = _stats(al, candidate_pool)
    f1_now = g["f1"][-1]
    delta = g["f1"][-1] - g["f1"][-2] if len(g["f1"]) > 1 else 0.0
    sB = torch.tensor([al.cycle / sim.N_CYCLES, len(al.labeled_indices) / al.total_samples,
                       (g["cap"] - g["used"]) / g["cap"], f1_now, delta, stats[:, 0].mean().item(),
                       stats[:, 0].std().item() if len(stats) > 1 else 0.0, stats[:, 3].mean().item()],
                      dtype=torch.float32)
    rec["state_B"] = [round(float(v), 5) for v in sB]
    if c.groupc_budget == "learned":
        with torch.no_grad():
            probs = torch.softmax(g["pb"](sB), -1)
        if getattr(c, "groupc_act", "sample") == "greedy":
            a = int(probs.argmax().item())
        else:
            a = int(torch.multinomial(probs, 1, generator=gen).item())
        rec["probs_B"] = [round(float(v), 4) for v in probs]
    else:
        a = sim.ACTIONS.index(1.0)
    mult = sim.ACTIONS[a]
    rec["action"] = mult
    if mult == 0.0:
        g["stopped"] = True
        rec["k"] = 0
        h["groupc"]["cycles"].append(rec)
        h.setdefault("cycle_budget", []).append(0)
        al.logger.info(f"Group C: policy chose STOP at cycle {al.cycle}")
        return [], None, None, 0
    k = min(int(round(mult * g["b0"])), g["cap"] - g["used"], len(candidate_pool))
    if c.groupc_choice == "learned":
        lab_fts = _stats(al, al.labeled_indices)[1]
        fS = sim.s_features(stats, fts, lab_fts)
        with torch.no_grad():
            if getattr(c, "groupc_act", "sample") == "greedy":
                order = torch.topk(g["ps"](fS), k).indices.tolist()
            else:
                order = sim.gumbel_topk(g["ps"](fS), k, gen)
    else:
        order = torch.randperm(len(candidate_pool), generator=gen)[:k].tolist()
    g["used"] += k
    rec["k"] = k
    h["groupc"]["cycles"].append(rec)
    selected = [candidate_pool[i] for i in order]
    info = [{"source": s, "index": i, "name": al._get_sample_name(s, i)} for s, i in selected]
    h.setdefault("selected_samples", []).append(info)
    h.setdefault("selected_train_count", []).append(sum(1 for s, _ in selected if s == "train"))
    h.setdefault("selected_pool_count", []).append(sum(1 for s, _ in selected if s == "pool"))
    h.setdefault("cycle_budget", []).append(k)
    al.logger.info(f"Group C: cycle {al.cycle} action x{mult} -> {k} images ({c.groupc_choice} choice)")
    return selected, None, None, k
