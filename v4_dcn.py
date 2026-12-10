"""v4: DCN-V2 neural re-ranker di atas fitur v3k (cache), untuk di-blend RRF dengan GBDT.

Validasi : python v4_dcn.py --cuts 71,78 [--loss bce|list|mix] [--seeds 3] [--epochs 8] [--drop knn] [--tag v4dcn]
Test     : python v4_dcn.py --test --epochs E [--seeds 5] ...   (train [71,74,78] -> prediksi user sample_submission)
Output   : cache/{tag}_pred_{cut}.parquet (user_id, product_id, s_dcn)
           cache/{tag}_test_scores.parquet (user_id, product_id, s_dcn)

Catatan desain:
- Kandidat & fitur PERSIS sama dengan v3k (cache/v3k_train_*, v3k_tgt_*, v3k_test_85). Tidak ada build ulang.
- cat_id/cat1_id/brand_id di cache TIDAK konsisten antar proses build (kode fisik pl.Categorical),
  jadi dipetakan ulang secara deterministik dari item.csv lewat product_id.
- Numerik: quantile transform (fit di data train) -> normal (ndtri), nilai hilang = 0 + flag hilang.
- Frame val/test dibaca per batch (RAM sempit) dan disimpan fp16 di VRAM.
Paper: Wang dkk., DCN V2, WWW 2021. DOI: 10.1145/3442381.3450078
"""
import argparse
import gc
import math
import time
import numpy as np
import polars as pl
import psutil
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import ndtri
import v2_pipeline as P
import v3_run as R

ap = argparse.ArgumentParser()
ap.add_argument("--cuts", default="71,78")
ap.add_argument("--test", action="store_true")
ap.add_argument("--src", default="v3k", help="tag cache fitur sumber")
ap.add_argument("--tag", default="v4dcn")
ap.add_argument("--loss", default="bce", choices=["bce", "list", "mix"])
ap.add_argument("--seeds", type=int, default=1)
ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--bs", type=int, default=4096)
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--wd", type=float, default=1e-4)
ap.add_argument("--drop", default="", help="prefix fitur yang dibuang, pisah koma (mis. knn)")
ap.add_argument("--deep", default="512,256,128")
ap.add_argument("--ncross", type=int, default=3)
ap.add_argument("--dropout", type=float, default=0.15)
ap.add_argument("--noid", action="store_true", help="tanpa embedding cat/brand")
ap.add_argument("--eval_every", type=int, default=1, help="cetak recall val tiap n epoch (0 = hanya akhir)")
ap.add_argument("--grid", default="", help="validasi banyak konfigurasi sekali muat data: 'nama:--epochs 2 --lr 1e-3;nama2:...'"
                                           " (opsi yang mengubah fitur, --drop/--src, tidak boleh di grid)")
a = ap.parse_args()
BASE_ARGV = a

DEV = "cuda"
NEG = 0.15
CAT_COLS = ["cat_id", "cat1_id", "brand_id"]
EMB_DIM = {"cat_id": 16, "cat1_id": 8, "brand_id": 16}
EXCL = set(R.EXCL) | set(CAT_COLS)
DROP = [d for d in a.drop.split(",") if d]
T0 = time.time()


def log(*s):
    print(f"[{time.time()-T0:6.0f}s | RAM bebas {psutil.virtual_memory().available/2**30:.1f}G | "
          f"VRAM {torch.cuda.memory_allocated()/2**30:.1f}G]", *s, flush=True)


# ---------------------------------------------------------------- id kategori stabil
def stable_ids():
    it = (pl.read_csv(P.DATA_DIR / "item.csv")
            .with_columns(pl.col("product_id").cast(pl.Int32),
                          pl.concat_str([pl.col(c).fill_null("") for c in ["category1", "category2", "category3"]],
                                        separator=">").alias("cat"),
                          pl.col("category1").fill_null("").alias("cat1")))
    out = it.select("product_id")
    for src, dst in [("cat", "cat_id"), ("cat1", "cat1_id"), ("brand", "brand_id")]:
        vals = sorted(it[src].drop_nulls().unique().to_list())
        mp = {v: i + 2 for i, v in enumerate(vals)}           # 0 = null/tak dikenal, 1 = cadangan
        out = out.with_columns(it[src].replace_strict(mp, default=0, return_dtype=pl.Int32).fill_null(0).alias(dst))
    return out, {c: int(out[c].max()) + 1 for c in CAT_COLS}


IDS, CARD = stable_ids()


def fix_ids(df):
    return df.drop([c for c in CAT_COLS if c in df.columns]).join(IDS, on="product_id", how="left").with_columns(
        [pl.col(c).fill_null(0) for c in CAT_COLS])


def col_np(df, f):
    return df[f].cast(pl.Float64).fill_nan(None).to_numpy().astype(np.float64)


# ---------------------------------------------------------------- preprocessing
class Prep:
    def __init__(self, df, feats):
        self.num = feats
        rng = np.random.default_rng(0)
        idx = np.sort(rng.choice(df.height, min(df.height, 800_000), replace=False))
        S = df[idx]
        L = np.linspace(0, 1, 513)
        self.q, self.flag = {}, []
        for f in self.num:
            x = col_np(S, f)
            m = np.isnan(x)
            if m.any():
                self.flag.append(f)
            v = x[~m]
            if v.size == 0:
                self.q[f] = (np.array([0.0]), np.array([0.5]))
                continue
            qs = np.quantile(v, L)
            uq, inv = np.unique(qs, return_inverse=True)
            lv = np.bincount(inv, weights=L) / np.bincount(inv)
            self.q[f] = (uq, lv)
        self.dim = len(self.num) + len(self.flag)

    def transform(self, df):
        n = df.height
        X = np.zeros((n, self.dim), np.float16)
        j = len(self.num)
        for i, f in enumerate(self.num):
            x = col_np(df, f)
            m = np.isnan(x)
            uq, lv = self.q[f]
            if uq.size == 1:
                z = np.zeros(n)
            else:
                u = np.clip(np.interp(x, uq, lv), 1e-3, 1 - 1e-3)
                z = ndtri(u)
            z[m] = 0.0
            X[:, i] = z
            if f in self.flag:
                X[:, j] = m
                j += 1
        C = df.select(CAT_COLS).to_numpy().astype(np.int16)
        return X, C


# ---------------------------------------------------------------- model
class DCN(nn.Module):
    def __init__(self, d_num, n_cross, deep, dropout, use_id):
        super().__init__()
        self.use_id = use_id
        self.embs = nn.ModuleList([nn.Embedding(CARD[c], EMB_DIM[c]) for c in CAT_COLS]) if use_id else None
        D = d_num + (sum(EMB_DIM.values()) if use_id else 0)
        self.emb_drop = nn.Dropout(0.1)
        self.cross = nn.ModuleList([nn.Linear(D, D) for _ in range(n_cross)])
        for c in self.cross:
            nn.init.normal_(c.weight, std=0.01); nn.init.zeros_(c.bias)
        layers, d = [], D
        for h in deep:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.SiLU(), nn.Dropout(dropout)]
            d = h
        self.deep = nn.Sequential(*layers)
        self.head = nn.Linear(D + d, 1)

    def forward(self, xn, xc):
        parts = [xn]
        if self.use_id:
            parts += [self.emb_drop(m(xc[:, i])) for i, m in enumerate(self.embs)]
        x0 = torch.cat(parts, 1)
        x = x0
        for w in self.cross:
            x = x0 * w(x) + x
        return self.head(torch.cat([x, self.deep(x0)], 1)).squeeze(1)


def list_loss(s, y, g):
    """softmax per user: tiap positif vs semua negatif user itu. Dijumlah per positif (bobot = jumlah beli, sejalan micro-recall)."""
    ng = int(g.max()) + 1
    neg = s.masked_fill(y > 0.5, float("-inf"))
    gmax = torch.full((ng,), float("-inf"), device=s.device).scatter_reduce(0, g, neg, "amax", include_self=True)
    gmax_safe = torch.where(torch.isfinite(gmax), gmax, torch.zeros_like(gmax))
    se = torch.zeros(ng, device=s.device).index_add(0, g, torch.exp(neg - gmax_safe[g]))
    lse = torch.log(se) + gmax_safe                      # -inf bila user tanpa negatif
    pos = y > 0.5
    return F.softplus(lse[g][pos] - s[pos]).sum() / pos.sum().clamp(min=1)


# ---------------------------------------------------------------- data
def load_train(cuts, feats_hint=None):
    tr = pl.concat([pl.read_parquet(P.CACHE / f"{a.src}_train_{c}_{NEG}.parquet") for c in cuts],
                   how="diagonal_relaxed").sort(["cut", "user_id"])
    return fix_ids(tr)


def feat_list(cols):
    f = [c for c in cols if c not in EXCL and not c.startswith("s_")]
    return [c for c in f if not any(c.startswith(d) for d in DROP)]


def to_gpu_train(tr, prep):
    X, C = prep.transform(tr)
    y = tr["y"].to_numpy().astype(np.float32)
    key = (tr["cut"].cast(pl.Int64) * 10_000_000 + tr["user_id"]).to_numpy()
    starts = np.r_[0, np.flatnonzero(np.diff(key)) + 1]
    lens = np.diff(np.r_[starts, key.size])
    g = np.repeat(np.arange(starts.size), lens)
    d = dict(X=torch.from_numpy(X).to(DEV), C=torch.from_numpy(C).to(DEV).long(), y=torch.from_numpy(y).to(DEV),
             g=torch.from_numpy(g).to(DEV), starts=torch.from_numpy(starts).to(DEV), lens=torch.from_numpy(lens).to(DEV))
    del X, C
    return d


def load_frame_gpu(path, prep, need):
    """Baca frame besar per batch -> fp16 di VRAM. Juga simpan user_id/product_id/is_repeat (numpy)."""
    pf = pq.ParquetFile(path)
    n = pf.metadata.num_rows
    Xg = torch.empty((n, prep.dim), dtype=torch.float16, device=DEV)
    Cg = torch.empty((n, len(CAT_COLS)), dtype=torch.int16, device=DEV)
    U = np.empty(n, np.int32); Pid = np.empty(n, np.int32); Rep = np.empty(n, np.int8)
    o = 0
    for b in pf.iter_batches(batch_size=400_000, columns=need):
        df = fix_ids(pl.from_arrow(b))
        X, C = prep.transform(df)
        k = df.height
        Xg[o:o + k] = torch.from_numpy(X).to(DEV)
        Cg[o:o + k] = torch.from_numpy(C).to(DEV)
        U[o:o + k] = df["user_id"].to_numpy(); Pid[o:o + k] = df["product_id"].to_numpy(); Rep[o:o + k] = df["is_repeat"].to_numpy()
        o += k
        del df, X, C, b
    assert o == n
    gc.collect()
    return Xg, Cg, U, Pid, Rep


@torch.no_grad()
def predict(model, Xg, Cg, bs=262_144):
    model.eval()
    out = torch.empty(Xg.shape[0], device=DEV)
    for i in range(0, Xg.shape[0], bs):
        out[i:i + bs] = model(Xg[i:i + bs].float(), Cg[i:i + bs].long())
    return out


class Evaluator:
    """recall@30 di GPU: urutkan per (user, skor desc), ambil 30 teratas, hitung yang dibeli."""

    def __init__(self, U, Pid, Rep, tv):
        key = U.astype(np.int64) * 10_000_000 + Pid
        tkey = (tv["user_id"].cast(pl.Int64) * 10_000_000 + tv["product_id"].cast(pl.Int64)).to_numpy()
        self.yv = torch.from_numpy(np.isin(key, tkey)).to(DEV)
        self.rep = torch.from_numpy(Rep.astype(bool)).to(DEV)
        uc, inv = np.unique(U, return_inverse=True)
        self.U = torch.from_numpy(inv).to(DEV)
        cnt = np.bincount(inv)
        self.ustart = torch.from_numpy(np.r_[0, np.cumsum(cnt)[:-1]]).to(DEV)
        self.T = tv.height

    def __call__(self, s):
        o1 = torch.argsort(s, descending=True, stable=True)
        o2 = torch.argsort(self.U[o1], stable=True)
        order = o1[o2]
        us = self.U[order]
        rank = torch.arange(order.numel(), device=DEV) - self.ustart[us]
        top = order[rank < P.TOP_N]
        h = self.yv[top]
        return h.sum().item() / self.T, (h & self.rep[top]).sum().item() / self.T, (h & ~self.rep[top]).sum().item() / self.T


# ---------------------------------------------------------------- training
def batches(d, loss, gen):
    N = d["X"].shape[0]
    if loss == "bce":
        perm = torch.randperm(N, device=DEV, generator=gen)
        for i in range(0, N, a.bs):
            yield perm[i:i + a.bs]
        return
    G = d["starts"].numel()
    gp = torch.randperm(G, device=DEV, generator=gen)
    lens_p, starts_p = d["lens"][gp], d["starts"][gp]
    ends = torch.cumsum(lens_p, 0)
    rows = starts_p.repeat_interleave(lens_p) + (torch.arange(N, device=DEV) - (ends - lens_p).repeat_interleave(lens_p))
    cuts = torch.searchsorted(ends, torch.arange(a.bs, N + a.bs, a.bs, device=DEV)).clamp(max=G - 1)
    bnd = torch.unique(torch.cat([ends[cuts], torch.tensor([N], device=DEV)])).tolist()
    prev = 0
    for e in bnd:
        if e > prev:
            yield rows[prev:e]
        prev = e


def train_one(d, seed, evaluator=None, Xv=None, Cv=None, tagline=""):
    torch.manual_seed(seed)
    gen = torch.Generator(device=DEV); gen.manual_seed(seed)
    model = DCN(d["X"].shape[1], a.ncross, [int(h) for h in a.deep.split(",")], a.dropout, not a.noid).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    N = d["X"].shape[0]
    steps = a.epochs * (math.ceil(N / a.bs) + 50)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1, anneal_strategy="cos")
    hist = []
    for ep in range(a.epochs):
        model.train()
        t, tot, nb = time.time(), 0.0, 0
        for idx in batches(d, a.loss, gen):
            xb, cb, yb = d["X"][idx].float(), d["C"][idx], d["y"][idx]
            s = model(xb, cb)
            if a.loss == "bce":
                l = F.binary_cross_entropy_with_logits(s, yb)
            else:
                g = d["g"][idx]
                g = g - g.min()
                _, g = torch.unique(g, return_inverse=True)
                l = list_loss(s, yb, g)
                if a.loss == "mix":
                    l = l + F.binary_cross_entropy_with_logits(s, yb) * 20.0
            opt.zero_grad(set_to_none=True)
            l.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if sched.last_epoch < steps - 1:
                sched.step()
            tot += l.item(); nb += 1
        msg = f"{tagline} seed {seed} ep {ep+1}/{a.epochs} loss {tot/nb:.4f} [{time.time()-t:.0f}s]"
        last = ep == a.epochs - 1
        if evaluator is not None and (last or (a.eval_every and (ep + 1) % a.eval_every == 0)):
            r = evaluator(predict(model, Xv, Cv))
            hist.append(r[0])
            msg += f" | val recall@30 {r[0]:.4f} (rep {r[1]:.4f} exp {r[2]:.4f})"
        log(msg)
    return model, hist


def grid_configs():
    import shlex
    import sys
    if not a.grid:
        return [(a.tag, a)]
    out = []
    for item in a.grid.split(";"):
        name, extra = item.split(":", 1)
        argv = [x for x in sys.argv[1:]]
        i = argv.index("--grid"); del argv[i:i + 2]
        ns = ap.parse_args(argv + shlex.split(extra))
        assert ns.drop == BASE_ARGV.drop and ns.src == BASE_ARGV.src, "fitur tidak boleh beda di dalam grid"
        out.append((f"{a.tag}_{name}", ns))
    return out


def main_grid(cuts):
    """Muat data sekali per cut, latih semua konfigurasi grid."""
    global a
    cfgs = grid_configs()
    res = {n: {} for n, _ in cfgs}
    for vc in cuts:
        a = BASE_ARGV
        log(f"=== VAL CUT {vc} | train {R.TRAIN_CUTS[vc]} | drop {DROP} | {len(cfgs)} konfigurasi ===")
        tr = load_train(R.TRAIN_CUTS[vc])
        feats = feat_list(tr.columns)
        prep = Prep(tr, feats)
        d = to_gpu_train(tr, prep)
        log(f"train {tr.height:,} baris ({int(tr['y'].sum()):,} pos) | {len(feats)} num + {len(prep.flag)} flag")
        del tr; gc.collect()
        tv = P.week_target(vc)
        P._ev = None; gc.collect()
        need = list(dict.fromkeys(["user_id", "product_id", "is_repeat"] + feats + CAT_COLS))
        Xv, Cv, U, Pid, Rep = load_frame_gpu(P.CACHE / f"{a.src}_tgt_{vc}.parquet", prep, need)
        ev = Evaluator(U, Pid, Rep, tv)
        for name, ns in cfgs:
            a = ns
            ens = torch.zeros(Xv.shape[0], device=DEV)
            hists = []
            for s in range(a.seeds):
                model, h = train_one(d, P.SEED + s, ev, Xv, Cv, tagline=f"[{name}] cut {vc}")
                hists.append(h)
                p = predict(model, Xv, Cv)
                ens += (p - p.mean()) / p.std()
                del model; torch.cuda.empty_cache()
            r = ev(ens)
            res[name][vc] = (r, np.mean(hists, axis=0))
            pl.DataFrame({"user_id": U, "product_id": Pid, "s_dcn": (ens / a.seeds).cpu().numpy()}).write_parquet(
                P.CACHE / f"{name}_pred_{vc}.parquet")
            log(f"[{name}] cut {vc} FINAL recall@30 {r[0]:.4f} (rep {r[1]:.4f} exp {r[2]:.4f})")
            del ens
        a = BASE_ARGV
        del Xv, Cv, d, ev; gc.collect(); torch.cuda.empty_cache()
    print("\nRINGKASAN GRID")
    for name, _ in cfgs:
        rr = res[name]
        hs = [h for _, h in rr.values()]
        m = np.mean(hs, axis=0) if all(len(h) == len(hs[0]) for h in hs) else []
        print(f"  {name:28s} " + " | ".join(f"{vc}: {r[0]:.4f}" for vc, (r, _) in rr.items())
              + f" | rata {np.mean([r[0] for r, _ in rr.values()]):.4f}"
              + ("  per-epoch rata: " + " ".join(f"{x:.4f}" for x in m) if len(m) else ""), flush=True)


def main_val(cuts):
    res = {}
    for vc in cuts:
        log(f"=== VAL CUT {vc} | train {R.TRAIN_CUTS[vc]} | loss {a.loss} | drop {DROP} ===")
        tr = load_train(R.TRAIN_CUTS[vc])
        feats = feat_list(tr.columns)
        prep = Prep(tr, feats)
        d = to_gpu_train(tr, prep)
        log(f"train {tr.height:,} baris ({int(tr['y'].sum()):,} pos, {d['starts'].numel():,} grup) | "
            f"{len(feats)} fitur num + {len(prep.flag)} flag hilang + {0 if a.noid else 3} id")
        del tr; gc.collect()
        tv = P.week_target(vc)
        P._ev = None; gc.collect()                       # buang event mentah dari RAM
        need = ["user_id", "product_id", "is_repeat"] + feats + CAT_COLS
        need = list(dict.fromkeys(need))
        Xv, Cv, U, Pid, Rep = load_frame_gpu(P.CACHE / f"{a.src}_tgt_{vc}.parquet", prep, need)
        ev = Evaluator(U, Pid, Rep, tv)
        log(f"val {Xv.shape[0]:,} baris | cand recall {ev.yv.sum().item()/ev.T:.4f}")
        ens = torch.zeros(Xv.shape[0], device=DEV)
        hists = []
        for s in range(a.seeds):
            model, h = train_one(d, P.SEED + s, ev, Xv, Cv, tagline=f"cut {vc}")
            hists.append(h)
            p = predict(model, Xv, Cv)
            ens += (p - p.mean()) / p.std()
            del model; torch.cuda.empty_cache()
            if a.seeds > 1:
                r = ev(ens)
                log(f"cut {vc} ensemble {s+1} seed: recall@30 {r[0]:.4f} (rep {r[1]:.4f} exp {r[2]:.4f})")
        r = ev(ens)
        res[vc] = (r, np.mean(hists, axis=0) if hists and len(hists[0]) else None)
        pl.DataFrame({"user_id": U, "product_id": Pid, "s_dcn": (ens / a.seeds).cpu().numpy()}).write_parquet(
            P.CACHE / f"{a.tag}_pred_{vc}.parquet")
        log(f"cut {vc} FINAL recall@30 {r[0]:.4f} (rep {r[1]:.4f} exp {r[2]:.4f}) -> cache/{a.tag}_pred_{vc}.parquet")
        del Xv, Cv, d, ev, ens; gc.collect(); torch.cuda.empty_cache()
    print("\nRINGKASAN", a.tag, vars(a))
    for vc, (r, h) in res.items():
        print(f"  cut {vc}: recall {r[0]:.4f} (rep {r[1]:.4f} exp {r[2]:.4f})"
              + ("" if h is None else "  per-epoch (rata seed): " + " ".join(f"{x:.4f}" for x in h)))
    print(f"  rata-rata: {np.mean([r[0] for r, _ in res.values()]):.4f}")
    if len(res) > 1 and all(h is not None and len(h) == a.epochs for _, h in res.values()):
        m = np.mean([h for _, h in res.values()], axis=0)
        print("  rata-rata per epoch:", " ".join(f"{x:.4f}" for x in m), f"| terbaik ep {int(np.argmax(m))+1}")


def main_test():
    cut = P.TEST_CUT
    log(f"=== TEST {cut} | train {R.TRAIN_CUTS[cut]} | loss {a.loss} | drop {DROP} | seeds {a.seeds} | epochs {a.epochs} ===")
    tr = load_train(R.TRAIN_CUTS[cut])
    feats = feat_list(tr.columns)
    prep = Prep(tr, feats)
    d = to_gpu_train(tr, prep)
    log(f"train {tr.height:,} baris ({int(tr['y'].sum()):,} pos) | {len(feats)} fitur")
    del tr; gc.collect()
    need = list(dict.fromkeys(["user_id", "product_id", "is_repeat"] + feats + CAT_COLS))
    Xt, Ct, U, Pid, _ = load_frame_gpu(P.CACHE / f"{a.src}_test_{cut}.parquet", prep, need)
    users = P.sub_users()
    assert set(np.unique(U).tolist()) <= set(users.to_list())
    log(f"test {Xt.shape[0]:,} baris, {np.unique(U).size:,} user")
    ens = torch.zeros(Xt.shape[0], device=DEV)
    for s in range(a.seeds):
        model, _ = train_one(d, P.SEED + s, tagline="test")
        p = predict(model, Xt, Ct)
        ens += (p - p.mean()) / p.std()
        del model; torch.cuda.empty_cache()
    out = pl.DataFrame({"user_id": U, "product_id": Pid, "s_dcn": (ens / a.seeds).cpu().numpy()})
    out.write_parquet(P.CACHE / f"{a.tag}_test_scores.parquet")
    log(f"tersimpan cache/{a.tag}_test_scores.parquet ({out.height:,} baris)")


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    if a.test:
        main_test()
    elif a.grid:
        main_grid([int(c) for c in a.cuts.split(",")])
    else:
        main_val([int(c) for c in a.cuts.split(",")])
