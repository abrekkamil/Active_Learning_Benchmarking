"""Group C stage 2: cheap simulator, the two policies and REINFORCE.

Pre-registration revision/2026-12-11_preregistration_groupC.md, addendum A (2026-12-11_groupC_addendum_A_simulator.md).

pi_B (budget and stop): once per cycle, samples one of ACTIONS = stop, 0.5, 1, 1.5, 2 (x b0).
pi_S (image choice): scores each shortlist image from 5 z-scored features; k images drawn by Gumbel top-k,
    log-probability = Plackett-Luce.
Reward per cycle: dF1_R - lam * k / (8 * b0).
"""
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ACTIONS = [0.0, 0.5, 1.0, 1.5, 2.0]          # 0.0 = stop
N_CYCLES = 8
SHORTLIST = 0.4


# ---------------------------------------------------------------- simulator model
class SmallUNet(nn.Module):
    """Same layout as src/networks/unet.py UNetExact (4 down, 4 up, BN), channels / 4."""

    def __init__(self, w=16, out=2):
        super().__init__()
        ch = [w, 2 * w, 4 * w, 8 * w, 16 * w]

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.Conv2d(o, o, 3, 1, 1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        self.enc = nn.ModuleList([block(3, ch[0]), block(ch[0], ch[1]), block(ch[1], ch[2]), block(ch[2], ch[3])])
        self.bott = block(ch[3], ch[4])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[4 - i], ch[3 - i], 2, 2) for i in range(4)])
        self.dec = nn.ModuleList([block(2 * ch[3 - i], ch[3 - i]) for i in range(4)])
        self.head = nn.Conv2d(ch[0], out, 1)

    def forward(self, x, feats=False):
        skips = []
        for e in self.enc:
            x = e(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        b = self.bott(x)
        x = b
        for i in range(4):
            x = self.up[i](x)
            x = self.dec[i](torch.cat([x, skips[3 - i]], 1))
        out = self.head(x)
        return (out, b.mean(dim=(2, 3))) if feats else out


def recompute_bn(model, x, bs=64):
    """BatchNorm statistics recomputed on the labelled set (cumulative average), as Group B's bn_recompute."""
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None
    model.train()
    with torch.no_grad():
        for i in range(0, len(x), bs):
            model(x[i:i + bs])
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.momentum = 0.1
    model.eval()


def train(model, opt, x, y, steps, gen, bs=8):
    model.train()
    for _ in range(steps):
        idx = torch.randint(len(x), (min(bs, len(x)),), generator=gen)
        loss = F.cross_entropy(model(x[idx]), y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


@torch.no_grad()
def f1(model, x, y, bs=128):
    model.eval()
    tp = fp = fn = 0
    for i in range(0, len(x), bs):
        p = model(x[i:i + bs]).argmax(1)
        t = y[i:i + bs]
        tp += ((p == 1) & (t == 1)).sum().item()
        fp += ((p == 1) & (t == 0)).sum().item()
        fn += ((p == 0) & (t == 1)).sum().item()
    return 2 * tp / max(2 * tp + fp + fn, 1)


@torch.no_grad()
def image_stats(model, x, bs=128):
    """Per image: entropy, 1-confidence, 1-margin, crack fraction (as the paper's state), pooled bottleneck features."""
    model.eval()
    rows, fts = [], []
    for i in range(0, len(x), bs):
        out, b = model(x[i:i + bs], feats=True)
        p = out.softmax(1)
        ent = -(p * torch.log(p + 1e-8)).sum(1).mean((1, 2))
        conf = p.max(1).values.mean((1, 2))
        top2 = p.topk(2, dim=1).values
        marg = (top2[:, 0] - top2[:, 1]).mean((1, 2))
        crack = (p.argmax(1) == 1).float().mean((1, 2))
        rows.append(torch.stack([ent, 1 - conf, 1 - marg, crack], 1))
        fts.append(F.normalize(b, dim=1))
    return torch.cat(rows), torch.cat(fts)


def s_features(stats, feats, lab_feats):
    """Addendum A1: 5 numbers per image, z-scored within the shortlist."""
    nov = 1 - (feats @ lab_feats.T).max(1).values
    f = torch.cat([stats, nov[:, None]], 1)
    return (f - f.mean(0)) / (f.std(0) + 1e-6)


# ---------------------------------------------------------------- policies
class PolicyB(nn.Module):
    def __init__(self, n_in=8, h=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, len(ACTIONS)))

    def forward(self, s):
        return self.net(s)


class PolicyS(nn.Module):
    def __init__(self, n_in=5, h=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1))

    def forward(self, f):
        return self.net(f).squeeze(-1)


def pl_logprob(scores, order):
    """Plackett-Luce log-probability of drawing `order` (in that order) without replacement."""
    lp = scores.new_zeros(())
    mask = torch.zeros_like(scores, dtype=torch.bool)
    for i in order:
        lp = lp + scores[i] - torch.logsumexp(scores.masked_fill(mask, -math.inf), 0)
        mask = mask.clone()
        mask[i] = True
    return lp


def gumbel_topk(scores, k, gen):
    g = -torch.log(-torch.log(torch.rand(scores.shape, generator=gen).clamp_min(1e-12)))
    return torch.topk(scores.detach() + g, k).indices.tolist()


# ---------------------------------------------------------------- one episode
def episode(data, pb, ps, cfg, seed, mode="BS", act="sample"):
    """Run one simulated AL run. mode: B/E (learned or even budget) + S/F (learned or random choice in shortlist).
    act: "sample" (as in training) or "greedy" (pi_B argmax, pi_S top-k without noise; addendum B).
    Returns a record with per-cycle states, actions and rewards (no gradients; the learner recomputes log-probs)."""
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    N = len(data["pool_x"])
    M = min(cfg["subpool"], N)
    sub = torch.randperm(N, generator=gen)[:M]
    X = data["pool_x"][sub].float()
    Y = data["pool_y"][sub].long()
    RX, RY = data["r_x"].float(), data["r_y"].long()
    n0 = max(2, round(cfg["init_frac"] * M))
    b0 = max(1, round(cfg["b0_frac"] * M))
    cap = N_CYCLES * b0
    lab = torch.zeros(M, dtype=torch.bool)
    lab[torch.randperm(M, generator=gen)[:n0]] = True

    model = SmallUNet(cfg["width"])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    train(model, opt, X[lab], Y[lab], cfg["warmup"], gen)
    recompute_bn(model, X[lab])
    f_prev = f_start = f1(model, RX, RY)
    d_prev, used = 0.0, 0
    rec = dict(sB=[], aB=[], sS=[], ordS=[], r=[], k=[], f1R=[f_start], b0=b0, M=M, n0=n0)
    for t in range(1, N_CYCLES + 1):
        unl = (~lab).nonzero().squeeze(1)
        stats, fts = image_stats(model, X[unl])
        n_short = max(1, int(SHORTLIST * len(unl)))
        top = stats[:, 0].topk(n_short).indices
        short = unl[top]
        remaining = cap - used
        sB = torch.tensor([t / N_CYCLES, lab.float().mean().item(), remaining / cap, f_prev, d_prev,
                           stats[top, 0].mean().item(), stats[top, 0].std().item() if n_short > 1 else 0.0,
                           stats[top, 3].mean().item()], dtype=torch.float32)
        if mode[0] == "B":
            with torch.no_grad():
                pr = F.softmax(pb(sB), -1)
                if act == "greedy":
                    a = int(pr.argmax().item())
                else:
                    a = int(torch.multinomial(pr, 1, generator=gen).item())
            mult = ACTIONS[a]
        else:
            a, mult = ACTIONS.index(1.0), 1.0
        if mult == 0.0 or remaining <= 0:
            rec["sB"].append(sB); rec["aB"].append(a); rec["sS"].append(None); rec["ordS"].append(None)
            rec["r"].append(0.0); rec["k"].append(0)
            break
        k = min(int(round(mult * b0)), remaining, n_short)
        if mode[1] == "S":
            fS = s_features(stats[top], fts[top], image_stats(model, X[lab])[1])
            with torch.no_grad():
                if act == "greedy":
                    order = torch.topk(ps(fS).detach(), k).indices.tolist()
                else:
                    order = gumbel_topk(ps(fS), k, gen)
        else:
            fS = None
            order = torch.randperm(n_short, generator=gen)[:k].tolist()
        lab[short[order]] = True
        used += k
        train(model, opt, X[lab], Y[lab], cfg["steps"], gen)
        recompute_bn(model, X[lab])
        f_new = f1(model, RX, RY)
        r = (f_new - f_prev) - cfg["lam"] * k / cap
        rec["sB"].append(sB); rec["aB"].append(a); rec["sS"].append(fS); rec["ordS"].append(order)
        rec["r"].append(r); rec["k"].append(k); rec["f1R"].append(f_new)
        d_prev, f_prev = f_new - f_prev, f_new
    rec["used"] = used
    rec["ret"] = rec["f1R"][-1] - f_start - cfg["lam"] * used / cap
    rec["stop_cycle"] = len(rec["k"]) if rec["k"] and rec["k"][-1] == 0 else None
    return rec


# ---------------------------------------------------------------- REINFORCE update
class Learner:
    def __init__(self, lr=3e-3, ent=0.01, base_rate=0.1):
        self.pb, self.ps = PolicyB(), PolicyS()
        self.ob = torch.optim.Adam(self.pb.parameters(), lr=lr)
        self.os = torch.optim.Adam(self.ps.parameters(), lr=lr)
        self.ent, self.rate = ent, base_rate
        self.base = np.zeros(N_CYCLES + 1)
        self.seen = np.zeros(N_CYCLES + 1, dtype=bool)

    def update(self, recs):
        lossB, lossS, n = 0.0, 0.0, 0
        rtg_all = []
        for rec in recs:
            r = np.array(rec["r"])
            rtg = np.cumsum(r[::-1])[::-1]
            rtg_all.append(rtg)
        # baseline per cycle index (moving average, updated after use)
        means = {}
        for rtg in rtg_all:
            for t, g in enumerate(rtg):
                means.setdefault(t, []).append(g)
        for rec, rtg in zip(recs, rtg_all):
            for t, g in enumerate(rtg):
                adv = g - (self.base[t] if self.seen[t] else np.mean(means[t]))
                logits = self.pb(rec["sB"][t])
                logp = F.log_softmax(logits, -1)
                lossB = lossB - adv * logp[rec["aB"][t]] - self.ent * -(logp.exp() * logp).sum()
                if rec["sS"][t] is not None:
                    lossS = lossS - adv * pl_logprob(self.ps(rec["sS"][t]), rec["ordS"][t])
                n += 1
        for t, v in means.items():
            self.base[t] = np.mean(v) if not self.seen[t] else (1 - self.rate) * self.base[t] + self.rate * np.mean(v)
            self.seen[t] = True
        self.ob.zero_grad(); self.os.zero_grad()
        ((lossB + lossS) / max(n, 1)).backward()
        self.ob.step(); self.os.step()
        return float(torch.as_tensor(lossB).detach()) / max(n, 1)
