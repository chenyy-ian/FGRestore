"""Original frozen-feature pair/probe architectures and fitting routines.

Extracted from the server P3 implementation. Loading this module does not train.
The pair and probe use global LayerNorm on their complete visual input.
"""
import hashlib,json,math,random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
TARGET_HEAD_PARAMS=3_180_000
PROBE_TARGET_PARAMS=500_000
EPOCHS=6
BATCH_PAIRS=64
LR=1e-3
WD=.01
GRAD_CLIP=1.0

def canonical_sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def solve_hidden(d_in, target=TARGET_HEAD_PARAMS):
    return max(32, round((target - 2 * d_in - 1) / (d_in + 2)))


class EqualCapPairMLP(nn.Module):
    def __init__(self, d_vis, d_extra=0, target_params=TARGET_HEAD_PARAMS):
        super().__init__()
        d_in = d_vis + d_extra
        hidden = solve_hidden(d_in, target_params)
        self.norm_vis = nn.LayerNorm(d_vis)
        self.mlp = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(0.2), nn.Linear(hidden, 1))

    def forward(self, x_vis, x_extra=None):
        h = self.norm_vis(x_vis)
        if x_extra is not None:
            h = torch.cat([h, x_extra], dim=-1)
        return self.mlp(h).squeeze(-1)


class EqualCapProbeMLP(nn.Module):
    def __init__(self, d_vis, d_extra=0):
        super().__init__()
        d_in = d_vis + d_extra
        hidden = solve_hidden(d_in, PROBE_TARGET_PARAMS)
        self.norm_vis = nn.LayerNorm(d_vis)
        self.mlp = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(0.2), nn.Linear(hidden, 1))

    def forward(self, x_vis, x_extra=None):
        h = self.norm_vis(x_vis)
        if x_extra is not None:
            h = torch.cat([h, x_extra], dim=-1)
        return self.mlp(h).squeeze(-1)


def train_pair(x_ab, ex_ab, x_ba, ex_ba, y, seed, device):
    seed_all(seed)
    m = EqualCapPairMLP(x_ab.shape[1], 0 if ex_ab is None else ex_ab.shape[1]).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
    n = len(y)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(EPOCHS * math.ceil(n / BATCH_PAIRS), 1))
    xa_g, xb_g, y_g = x_ab.to(device), x_ba.to(device), y.to(device)
    ea_g = ex_ab.to(device) if ex_ab is not None else None
    eb_g = ex_ba.to(device) if ex_ba is not None else None
    m.train()
    for ep in range(EPOCHS):
        perm = torch.from_numpy(np.random.default_rng(int(canonical_sha([seed, ep, "perm"])[:16], 16)).permutation(n)).to(device)
        sw = torch.from_numpy(np.random.default_rng(int(canonical_sha([seed, ep, "swap"])[:16], 16)).random(n) < 0.5).to(device)
        for st in range(0, n, BATCH_PAIRS):
            idx = perm[st : st + BATCH_PAIRS]
            s = sw[st : st + BATCH_PAIRS]
            xv = torch.where(s.unsqueeze(1), xb_g[idx], xa_g[idx])
            xe = torch.where(s.unsqueeze(1), eb_g[idx], ea_g[idx]) if ea_g is not None else None
            yt = torch.where(s, 1.0 - y_g[idx], y_g[idx])
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(m(xv, xe), yt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), GRAD_CLIP)
            opt.step()
            sched.step()
    m.eval()
    return m


@torch.inference_mode()
def pred_pair(m, x_ab, ex_ab, x_ba, ex_ba, device, bs=1024):
    ps = []
    for st in range(0, x_ab.shape[0], bs):
        xe1 = ex_ab[st : st + bs].to(device) if ex_ab is not None else None
        xe2 = ex_ba[st : st + bs].to(device) if ex_ba is not None else None
        p1 = torch.sigmoid(m(x_ab[st : st + bs].to(device), xe1))
        p2 = 1.0 - torch.sigmoid(m(x_ba[st : st + bs].to(device), xe2))
        ps.append((0.5 * (p1 + p2)).cpu().numpy())
    return np.concatenate(ps, 0)


def train_probe(xv, ex, y, seed, device):
    seed_all(seed)
    m = EqualCapProbeMLP(xv.shape[1], 0 if ex is None else ex.shape[1]).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
    n, bs, ep_n = len(y), 64, 8
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(ep_n * math.ceil(n / bs), 1))
    pos_w = torch.tensor([float((y == 0).sum()) / max(float((y == 1).sum()), 1.0)], device=device)
    xg, yg = xv.to(device), y.to(device)
    eg = ex.to(device) if ex is not None else None
    m.train()
    for ep in range(ep_n):
        perm = torch.from_numpy(np.random.default_rng(int(canonical_sha([seed, ep, "probe"])[:16], 16)).permutation(n)).to(device)
        for st in range(0, n, bs):
            idx = perm[st : st + bs]
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(m(xg[idx], eg[idx] if eg is not None else None), yg[idx], pos_weight=pos_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), GRAD_CLIP)
            opt.step()
            sched.step()
    m.eval()
    return m


@torch.inference_mode()
def pred_probe(m, xv, ex, device):
    return torch.sigmoid(m(xv.to(device), ex.to(device) if ex is not None else None)).cpu().numpy()
