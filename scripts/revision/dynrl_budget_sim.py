"""Toy check (CPU, seconds): how far can dyn_rl's budget scale move in one run?

Copies the update rule of src/rl_active_learning.py (query + run_cycle):
  scale = lo + (hi-lo)*sigmoid(z), budget deterministic (not sampled),
  loss = -(A * (sum log p_images + log sigmoid(z))) - beta*(H_images + H_bern(z)),
  Adam lr 1e-4, grad clip 1.0, baseline momentum 0.9, temperature 0.95**cycle.
Uses the logged per-cycle rewards of each Group A dyn_rl run. States are synthetic
(two input scales), so this bounds the movement; it does not replay the run.
Output: results/revision_dynrl/budget_sim.json
"""
import json, sys, glob, os
import torch, torch.nn.functional as F
torch.set_num_threads(1)
import torch.nn as nn

class PolicyNet(nn.Module):  # verbatim copy of src/models.py PolicyNet (import pulls sklearn)
    def __init__(self, state_dim, hidden_dim, num_budget_options):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(state_dim, hidden_dim), nn.ReLU(),
                                     nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        self.image_head = nn.Linear(hidden_dim, 1)
        self.budget_head = nn.Linear(hidden_dim, 1)
    def forward(self, x, global_state=None):
        h = self.encoder(x)
        image_logits = self.image_head(h).squeeze(-1)
        budget_logit = None
        if global_state is not None:
            g = self.encoder(global_state.unsqueeze(0))
            budget_logit = self.budget_head(g).squeeze()
        return image_logits, budget_logit

RUNS = {
 "deepcrack": glob.glob("results/revision_2026-12/deepcrack/12_09/rv_deepcrack_dyn_rl*.json")[0],
 "crackseg9k_pg": glob.glob("results/revision_2026-12_ham/crackseg9k_pg/12_09/rv_crackseg9k_pg_dyn_rl*.json")[0],
 "omnicrack30k": glob.glob("results/revision_2026-12/omnicrack30k/12_09/rv_omnicrack30k_dyn_rl*.json")[0],
}
NCAND = {"deepcrack": 80, "crackseg9k_pg": 400, "omnicrack30k": 400}  # capped at 400 to keep it light (Adam steps barely depend on it)

def sim(rewards, budgets, ncand, seed, in_scale, state_dim=1027, hid=256, lr=1e-4, beta=0.01):
    torch.manual_seed(seed)
    pol = PolicyNet(state_dim, hid, 1)
    opt = torch.optim.Adam(pol.parameters(), lr=lr)
    base_r, zs = 0.0, []
    for c, (r, b) in enumerate(zip(rewards, budgets), start=1):
        temp = max(0.5, 1.0 * 0.95 ** c)
        st = in_scale * torch.randn(ncand, state_dim).abs()
        il, z = pol(st, st.mean(0))
        zs.append(float(z))
        p = F.softmax(il / temp, 0).clamp_min(1e-12)
        sel = torch.multinomial(p, num_samples=min(b, ncand), replacement=False)
        ratio = torch.sigmoid(z)
        lp = torch.log(p[sel]).sum() + torch.log(ratio + 1e-12)
        ent = -(p * torch.log(p)).sum() - (ratio * torch.log(ratio + 1e-12) + (1 - ratio) * torch.log(1 - ratio + 1e-12))
        A = r - base_r
        base_r = 0.9 * base_r + 0.1 * r
        loss = -(A * lp) - beta * ent
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt.step()
    with torch.no_grad():
        zs.append(float(pol(st, st.mean(0))[1]))
    return zs

out = {}
for name, f in RUNS.items():
    h = json.load(open(f)); h = h.get("history", h)
    rew, bud = h["reward_final"], h["cycle_budget"]
    for in_scale in (0.1, 1.0):
        moves, starts = [], []
        for s in range(20):
            zs = sim(rew, bud, NCAND[name], s, in_scale)
            sc = [0.5 + 1 / (1 + pow(2.718281828, -z)) for z in zs]
            starts.append(sc[0]); moves.append(max(sc) - min(sc))
        moves.sort(); starts.sort()
        out[f"{name}_in{in_scale}"] = dict(
            start_scale_p05_p50_p95=[round(starts[1], 3), round(starts[10], 3), round(starts[18], 3)],
            range_over_run_p50_p95_max=[round(moves[10], 4), round(moves[18], 4), round(moves[-1], 4)])
        print(name, in_scale, out[f"{name}_in{in_scale}"])
os.makedirs("results/revision_dynrl", exist_ok=True)
json.dump(out, open("results/revision_dynrl/budget_sim.json", "w"), indent=1)
