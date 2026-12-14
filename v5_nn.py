"""v5: neural re-ranker (DCN-V2 + MLP) di atas frame kandidat yang sama dengan GBDT.

Loss (per grup = (cut, user)):
  bce  : pointwise binary cross-entropy
  pair : RankNet, softplus(s_neg - s_pos) untuk semua pasangan pos x neg dalam grup
  list : softmax listwise, -log softmax(s)[pos] (rata-rata per positif)
  mix  : list + 0.5*bce
Preprocessing: tiap fitur -> rank-gauss lewat kuantil train (256 titik) + indikator NaN.
Wang dkk., DCN V2, WWW 2021. DOI: 10.1145/3442381.3450078
"""
import os
import time

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = "cuda" if torch.cuda.is_available() and os.environ.get("NN_DEVICE", "cuda") == "cuda" else "cpu"


class Prep:
    def __init__(self, X, nq=256):
        qs = np.linspace(0, 1, nq)
        self.q = []
        for j in range(X.shape[1]):
            c = X[:, j]
            c = c[np.isfinite(c)]
            self.q.append(np.unique(np.quantile(c, qs)) if c.size else np.array([0.0]))
        self.nan_cols = np.where(np.isnan(X).any(0))[0]

    def __call__(self, X):
        out = np.empty((X.shape[0], X.shape[1] + len(self.nan_cols)), dtype=np.float32)
        for j, q in enumerate(self.q):
            c = X[:, j]
            if len(q) < 2:
                out[:, j] = 0.0
                continue
            r = np.interp(np.nan_to_num(c, nan=q[0]), q, np.linspace(0, 1, len(q)))
            out[:, j] = np.clip((r - 0.5) * 3.4, -3, 3)     # ~ rank-gauss kasar, cepat
            out[np.isnan(c), j] = 0.0
        if len(self.nan_cols):
            out[:, X.shape[1]:] = np.isnan(X[:, self.nan_cols])
        return out


class DCN(nn.Module):
    def __init__(self, d, n_cross=3, hid=(512, 256, 128), drop=0.15):
        super().__init__()
        self.bn = nn.BatchNorm1d(d)
        self.cross = nn.ModuleList([nn.Linear(d, d) for _ in range(n_cross)])
        layers, h0 = [], d
        for h in hid:
            layers += [nn.Linear(h0, h), nn.BatchNorm1d(h), nn.SiLU(), nn.Dropout(drop)]
            h0 = h
        self.deep = nn.Sequential(*layers)
        self.out = nn.Linear(d + h0, 1)

    def forward(self, x):
        x0 = self.bn(x)
        xc = x0
        for lin in self.cross:
            xc = x0 * lin(xc) + xc
        return self.out(torch.cat([xc, self.deep(x0)], 1)).squeeze(1)


def _groups(tr):
    g = tr.select((pl.col("cut").cast(pl.Int64) * 10_000_000 + pl.col("user_id")).alias("q"))["q"].to_numpy()
    assert (np.diff(g) >= 0).all(), "frame harus urut per (cut, user)"
    starts = np.r_[0, np.where(np.diff(g) != 0)[0] + 1]
    ends = np.r_[starts[1:], len(g)]
    return starts, ends


def _loss(s, y, mask, kind):
    """s, y, mask: [G, L] (padded)."""
    neg_inf = torch.finfo(s.dtype).min / 4
    if kind in ("bce", "mix"):
        lb = (F.binary_cross_entropy_with_logits(s, y, reduction="none") * mask).sum() / mask.sum()
        if kind == "bce":
            return lb
    if kind in ("list", "mix"):
        sm = s.masked_fill(mask == 0, neg_inf)
        lse = torch.logsumexp(sm, 1, keepdim=True)
        ll = -((sm - lse) * y).sum() / y.sum().clamp(min=1)
        return ll if kind == "list" else ll + 0.5 * lb
    if kind == "pair":
        pos = (y > 0) & (mask > 0)
        neg = (y == 0) & (mask > 0)
        d = s.unsqueeze(1) - s.unsqueeze(2)            # [G, Lpos_i, Lneg_j] = s_j - s_i
        pm = pos.unsqueeze(2) & neg.unsqueeze(1)
        return (F.softplus(d) * pm).sum() / pm.sum().clamp(min=1)
    raise ValueError(kind)


class NNRanker:
    def __init__(self, loss="pair", epochs=8, lr=2e-3, gb=256, seed=42, wd=1e-5, **kw):
        self.loss, self.epochs, self.lr, self.gb, self.seed, self.wd, self.kw = loss, epochs, lr, gb, seed, wd, kw

    def fit(self, tr, feats, evalfn=None):
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        Xr = tr.select(feats).to_numpy().astype(np.float32)
        Xr[~np.isfinite(Xr)] = np.nan
        self.prep = Prep(Xr)
        X = torch.from_numpy(self.prep(Xr)); del Xr
        y = torch.from_numpy(tr["y"].to_numpy().astype(np.float32))
        st, en = _groups(tr)
        G = len(st)
        self.net = DCN(X.shape[1], **self.kw).to(DEV)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        steps = self.epochs * ((G + self.gb - 1) // self.gb)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=steps, pct_start=0.1)
        lens = en - st
        Xd, yd = X.to(DEV), y.to(DEV)
        for ep in range(self.epochs):
            self.net.train(); t = time.time(); tot = 0.0
            order = np.random.permutation(G)
            # kelompokkan grup dengan panjang mirip supaya padding kecil
            chunks = [order[i:i + self.gb * 32] for i in range(0, G, self.gb * 32)]
            batches = []
            for ch in chunks:
                ch = ch[np.argsort(lens[ch])]
                batches += [ch[i:i + self.gb] for i in range(0, len(ch), self.gb)]
            np.random.shuffle(batches)
            for b in batches:
                L = int(lens[b].max())
                idx = st[b][:, None] + np.arange(L)[None, :]
                m = np.arange(L)[None, :] < lens[b][:, None]
                idx = np.where(m, idx, st[b][:, None])
                it = torch.from_numpy(idx).to(DEV); mt = torch.from_numpy(m.astype(np.float32)).to(DEV)
                flat = it.reshape(-1)
                s = self.net(Xd[flat]).reshape(it.shape)
                loss = _loss(s, yd[flat].reshape(it.shape) * mt, mt, self.loss)
                opt.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                opt.step(); sch.step(); tot += loss.item()
            msg = f"      nn[{self.loss}] ep {ep+1}/{self.epochs} loss {tot/len(batches):.4f} ({time.time()-t:.0f}s)"
            if evalfn is not None:
                msg += f" | {evalfn(self)}"
            print(msg, flush=True)
        del Xd, yd
        torch.cuda.empty_cache()
        return self

    @torch.no_grad()
    def predict(self, Xr, chunk=100_000):
        self.net.eval()
        Xr = Xr.astype(np.float32); Xr[~np.isfinite(Xr)] = np.nan
        out = []
        for i in range(0, len(Xr), chunk):
            x = torch.from_numpy(self.prep(Xr[i:i + chunk])).to(DEV)
            out.append(self.net(x).float().cpu().numpy())
        return np.concatenate(out)


def fit_nn(tr, feats, loss="pair", seed=42, **kw):
    ep = int(os.environ.get("NN_EPOCHS", kw.pop("epochs", 8)))
    return NNRanker(loss=loss, seed=seed, epochs=ep, **kw).fit(tr, feats)
