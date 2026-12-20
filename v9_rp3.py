"""v9 RP3beta (Paudel dkk. 2017, ACM TiiS, DOI: 10.1145/2955101; dievaluasi ulang Dacrema dkk. 2019, RecSys,
DOI: 10.1145/3298689.3347058): random walk user->item->user->item dgn penalti popularitas item^beta.
Semua item (bukan top-30k seperti EASE), jadi bisa menjangkau ekor panjang.

W_ij = sum_u P(i->u) P(u->j) / pop_j^beta, top-K per baris; skor user = x_u W (x_u = riwayat berbobot recency).
python v9_rp3.py probe 78           -> recall sumber + hit baru di luar v8/v8w, beberapa beta
python v9_rp3.py feats 57,...,85    -> cache/{PFX}r_{cut}.parquet (rp_s, rp_rel, rp_rk) utk kandidat v8
"""
import os
import sys
import time

import numpy as np
import polars as pl
import scipy.sparse as sp

import v2_pipeline as P
from v8_simple import _users, SALE

PFX = os.environ.get("V8PFX", "v8")
WIN = int(os.environ.get("RP_WIN", 56))
TOPK = int(os.environ.get("RP_TOPK", 200))
MAXU = 60          # maks item per user dalam graf


def graph(ev, cut):
    t = time.time()
    h = ev.filter((pl.col("day") < cut) & (pl.col("day") >= cut - WIN) & ~pl.col("day").is_between(*SALE))
    ui = (h.group_by("user_id", "product_id").agg(pl.col("day").max().alias("last"),
                                                  (1 + pl.col("cart").max() + 2 * pl.col("buy").max()).alias("w"))
            .sort(["user_id", "last"], descending=[False, True]).group_by("user_id", maintain_order=True).head(MAXU))
    items = ui.select("product_id").unique().sort("product_id").with_row_index("j")
    users = ui.select("user_id").unique().sort("user_id").with_row_index("i")
    x = ui.join(items, on="product_id").join(users, on="user_id")
    X = sp.csr_matrix((x["w"].cast(pl.Float32).to_numpy(), (x["i"].to_numpy(), x["j"].to_numpy())),
                      shape=(users.height, items.height))
    du = np.asarray(X.sum(1)).ravel(); di = np.asarray(X.sum(0)).ravel()
    Pui = sp.diags(1 / np.maximum(du, 1e-9)) @ X
    Piu = sp.diags(1 / np.maximum(di, 1e-9)) @ X.T.tocsr()
    W = (Piu @ Pui).tocsr()
    W.setdiag(0); W.eliminate_zeros()
    pop = np.asarray((X > 0).sum(0)).ravel().astype(np.float32)
    print(f"  graf cut {cut}: {users.height:,} user, {items.height:,} item, W nnz {W.nnz:,} [{time.time() - t:.0f}s]", flush=True)
    return items, W, pop


def prune(W, pop, beta, k=TOPK):
    Wb = (W @ sp.diags(1 / np.power(np.maximum(pop, 1), beta))).tocsr()
    rows, cols, vals = [], [], []
    for r in range(Wb.shape[0]):
        a, b = Wb.indptr[r], Wb.indptr[r + 1]
        if b == a:
            continue
        v = Wb.data[a:b]; c = Wb.indices[a:b]
        if b - a > k:
            s = np.argpartition(-v, k)[:k]; v, c = v[s], c[s]
        rows.append(np.full(len(v), r, np.int32)); cols.append(c); vals.append(v)
    rows, cols, vals = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
    return sp.csr_matrix((vals / vals.max(), (rows, cols)), shape=Wb.shape)


def uvec(ev, cut, items, users):
    """riwayat user (semua hari < cut) berbobot recency + tipe event, dinormalisasi per user."""
    h = ev.filter(pl.col("day") < cut).join(users, on="user_id", how="semi")
    ui = (h.group_by("user_id", "product_id").agg(pl.col("day").max().alias("last"), pl.col("cart").max(), pl.col("buy").max())
            .with_columns(((1 + pl.col("cart") + pl.col("buy")) / (1 + (cut - 1 - pl.col("last")) / 3.0)).cast(pl.Float32).alias("w")))
    us = users.select("user_id").unique().sort("user_id").with_row_index("i")
    x = ui.join(items, on="product_id").join(us, on="user_id")
    X = sp.csr_matrix((x["w"].to_numpy(), (x["i"].to_numpy(), x["j"].to_numpy())), shape=(us.height, items.height))
    return us, X, ui.select("user_id", "product_id")


def topn(us, items, S, n, seen):
    out = []
    pid = items["product_id"].to_numpy(); uid = us["user_id"].to_numpy()
    S = S.tocsr()
    for r in range(S.shape[0]):
        a, b = S.indptr[r], S.indptr[r + 1]
        if b == a:
            continue
        v = S.data[a:b]; c = S.indices[a:b]
        if b - a > n:
            s = np.argpartition(-v, n)[:n]; v, c = v[s], c[s]
        out.append(pl.DataFrame({"user_id": np.full(len(v), uid[r]), "product_id": pid[c], "rp_s": v.astype(np.float32)}))
    d = pl.concat(out).with_columns(pl.col("user_id").cast(pl.Int32), pl.col("product_id").cast(pl.Int32))
    d = d.join(seen.with_columns(pl.col("user_id").cast(pl.Int32), pl.col("product_id").cast(pl.Int32)), on=["user_id", "product_id"], how="anti")
    return d.with_columns(pl.col("rp_s").rank("ordinal", descending=True).over("user_id").alias("rp_rk"))


def probe(cut):
    ev, _ = P.load()
    users = _users(cut)
    items, W, pop = graph(ev, cut)
    us, X, seen = uvec(ev, cut, items, users)
    tv = P.week_target(cut); N = tv.height
    have = pl.concat([pl.read_parquet(P.CACHE / f"{f}_{cut}.parquet", columns=["user_id", "product_id"]) for f in (PFX, PFX + "w")]).unique()
    for beta in [float(b) for b in os.environ.get("RP_BETAS", "0,0.3,0.5,0.7").split(",")]:
        t = time.time()
        Wb = prune(W, pop, beta)
        d = topn(us, items, X @ Wb, 300, seen)
        h = tv.join(d, on=["user_id", "product_id"]).cast({"user_id": pl.Int32, "product_id": pl.Int32})
        new = h.join(have.cast({"user_id": pl.Int32, "product_id": pl.Int32}), on=["user_id", "product_id"], how="anti")
        print(f"beta {beta}: " + " ".join(f"@{k} {h.filter(pl.col('rp_rk') <= k).height / N:.4f}/new {new.filter(pl.col('rp_rk') <= k).height / N:.4f}"
                                         for k in (30, 100, 300)) + f" [{time.time() - t:.0f}s]", flush=True)


def feats(cuts, beta):
    ev, _ = P.load()
    for cut in cuts:
        t = time.time()
        users = _users(cut)
        items, W, pop = graph(ev, cut)
        us, X, seen = uvec(ev, cut, items, users)
        S = (X @ prune(W, pop, beta)).tocsr()
        cand = pl.read_parquet(P.CACHE / f"{PFX}_{cut}.parquet", columns=["user_id", "product_id"])
        # skor pasangan kandidat langsung dari S
        jm = dict(zip(items["product_id"].to_list(), range(items.height)))
        im = dict(zip(us["user_id"].to_list(), range(us.height)))
        ci = np.array([im.get(u, -1) for u in cand["user_id"].to_list()]); cj = np.array([jm.get(p, -1) for p in cand["product_id"].to_list()])
        ok = (ci >= 0) & (cj >= 0)
        s = np.full(cand.height, np.nan, np.float32)
        s[ok] = np.asarray(S[ci[ok], cj[ok]]).ravel()
        s[s == 0] = np.nan
        d = cand.with_columns(pl.Series("rp_s", s)).with_columns(pl.col("rp_s").fill_nan(None))
        mx = d.group_by("user_id").agg(pl.col("rp_s").max().alias("_m"))
        d = (d.join(mx, on="user_id", how="left").with_columns((pl.col("rp_s") / pl.col("_m")).alias("rp_rel"),
                                                               pl.col("rp_s").rank("ordinal", descending=True).over("user_id").cast(pl.Float32).alias("rp_rk"))
               .drop("_m").with_columns(pl.col("rp_s").log()))
        suf = os.environ.get("RP_SUF", "r")
        if suf != "r":
            d = d.rename({c: c.replace("rp_", f"{suf}_") for c in d.columns if c.startswith("rp_")})
        d.write_parquet(P.CACHE / f"{PFX}{suf}_{cut}.parquet")
        print(f"{PFX}r {cut}: {d.height:,} baris, null {d[d.columns[2]].null_count() / d.height:.3f} [{time.time() - t:.0f}s]", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "probe":
        probe(int(sys.argv[2]))
    else:
        feats([int(c) for c in sys.argv[2].split(",")], float(os.environ.get("RP_BETA", 0.5)))
