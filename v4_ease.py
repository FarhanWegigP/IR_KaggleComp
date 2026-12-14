"""EASE (Steck, 2019, WWW, DOI: 10.1145/3308558.3313710): autoencoder linear item-item closed-form.
Dipakai karena kuat untuk recall pada data implisit dan murah (satu inversi matriks).

Per cut: item = top-N_ITEMS item menurut jumlah user (56 hari, tanpa hari sale), X = user x item biner (56 hari).
B = I - P / diag(P), P = (X^T X + lam I)^-1, diag(B) = 0.
Skor user = x_u B, dengan x_u = bobot recency riwayat user (day < cut).
Sumber kandidat 'ease' (top-K) + fitur pasangan ease_s / ease_rel / ease_rk.
"""
import gc
import time

import numpy as np
import polars as pl
import scipy.sparse as sp
import torch

import v2_pipeline as P
import v3_build as B

CFG = dict(n_items=30000, lam=300.0, window=56, k=100)
DEV = "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 8e9 else "cpu"


def fit(cut, c=CFG):
    p = P.CACHE / f"ease_{cut}_{c['n_items']}_{int(c['lam'])}.npz"
    h = B._ihist(cut).filter(pl.col("day") >= cut - c["window"]).select("user_id", "product_id").unique()
    items = (h.group_by("product_id").len().sort(["len", "product_id"], descending=[True, False]).head(c["n_items"])
               .select("product_id").with_row_index("j").with_columns(pl.col("j").cast(pl.Int32)))
    if p.exists():
        return items, np.load(p)["B"]
    t = time.time()
    x = h.join(items, on="product_id").with_columns(pl.col("user_id").rank("dense").cast(pl.Int32).alias("i") - 1)
    X = sp.csr_matrix((np.ones(x.height, np.float32), (x["i"].to_numpy(), x["j"].to_numpy())),
                      shape=(int(x["i"].max()) + 1, items.height))
    G = (X.T @ X).toarray().astype(np.float32)
    G[np.diag_indices_from(G)] += c["lam"]
    Gt = torch.from_numpy(G).to(DEV)
    del G; gc.collect()
    Pm = torch.linalg.inv(Gt)
    del Gt
    Bm = -Pm / torch.diagonal(Pm)[None, :]
    Bm.fill_diagonal_(0.0)
    Bn = Bm.cpu().numpy().astype(np.float32)
    del Pm, Bm; gc.collect()
    np.savez(p, B=Bn)
    print(f"  ease cut {cut}: {X.shape[0]:,} user x {items.height:,} item ({time.time()-t:.0f}s, {DEV})", flush=True)
    return items, Bn


class EaseSource:
    name = "ease"

    def __init__(self, k=CFG["k"]):
        self.k = k
        self._c = {}

    def _scores_iter(self, cut, users):
        items, Bm = (self._c[cut] if cut in self._c else self._c.setdefault(cut, fit(cut)))
        ev, _ = P.load()
        uh = (ev.filter(pl.col("day") < cut).join(pl.DataFrame({"user_id": users.cast(pl.Int32).unique()}), on="user_id", how="semi")
                .join(items, on="product_id")
                .group_by("user_id", "j").agg(((1 + 2 * pl.col("cart") + 3 * pl.col("buy")) / (1 + (cut - pl.col("day")) / 7.0)).sum().alias("w")))
        uids = uh["user_id"].unique().sort()
        um = pl.DataFrame({"user_id": uids, "i": np.arange(len(uids), dtype=np.int32)})
        uh = uh.join(um, on="user_id")
        X = sp.csr_matrix((uh["w"].to_numpy().astype(np.float32), (uh["i"].to_numpy(), uh["j"].to_numpy())), shape=(len(uids), items.height))
        Bt = torch.from_numpy(Bm).to(DEV)
        for i in range(0, X.shape[0], 4096):
            xb = torch.from_numpy(X[i:i + 4096].toarray()).to(DEV)
            yield uids[i:i + 4096], (xb @ Bt)
        del Bt

    def release(self):
        self._c = {}
        gc.collect()

    @torch.no_grad()
    def topk(self, cut, users):
        items = None
        ru, rj, rs = [], [], []
        for uid, S in self._scores_iter(cut, users):
            v, ix = torch.topk(S, self.k, dim=1)
            ru.append(np.repeat(uid.to_numpy(), self.k)); rj.append(ix.flatten().cpu().numpy()); rs.append(v.flatten().cpu().numpy())
        items = self._c[cut][0]
        df = pl.DataFrame({"user_id": np.concatenate(ru).astype(np.int32), "j": np.concatenate(rj).astype(np.int32),
                           "score": np.concatenate(rs).astype(np.float32)})
        return {self.name: df.join(items, on="j").select("user_id", "product_id", "score")}

    @torch.no_grad()
    def pair_feats(self, cut, f):
        keys = f.select("user_id", "product_id")
        users = keys["user_id"].unique()
        parts = []
        for uid, S in self._scores_iter(cut, users):
            items = self._c[cut][0]
            sub = (keys.join(pl.DataFrame({"user_id": uid}), on="user_id", how="semi").join(items, on="product_id", how="left")
                       .join(pl.DataFrame({"user_id": uid, "i": np.arange(len(uid), dtype=np.int32)}), on="user_id"))
            ok = sub["j"].is_not_null().to_numpy()
            vals = np.full(sub.height, np.nan, np.float32)
            if ok.any():
                ii = torch.from_numpy(sub["i"].to_numpy()[ok].astype(np.int64)).to(S.device)
                jj = torch.from_numpy(sub["j"].to_numpy()[ok].astype(np.int64)).to(S.device)
                vals[ok] = S[ii, jj].cpu().numpy()
            mx = S.max(1).values.cpu().numpy()
            parts.append(sub.select("user_id", "product_id", "i").with_columns(
                pl.Series("ease_s", vals),
                (pl.Series("ease_s", vals) / pl.Series(mx[sub["i"].to_numpy()]).clip(1e-6, None)).cast(pl.Float32).alias("ease_rel")).drop("i"))
        sc = pl.concat(parts)
        sc = sc.with_columns(pl.col("ease_s").rank("min", descending=True).over("user_id").cast(pl.Float32).alias("ease_rk"))
        j = keys.join(sc, on=["user_id", "product_id"], how="left", maintain_order="left")
        return {c: j[c].to_numpy() for c in ["ease_s", "ease_rel", "ease_rk"]}


def probe(cut=78, ks=(30, 100, 200)):
    tv = P.week_target(cut)
    src = EaseSource(k=max(ks))
    top = src.topk(cut, tv["user_id"].unique())["ease"].with_columns(
        pl.col("score").rank("ordinal", descending=True).over("user_id").alias("r"))
    ev, _ = P.load()
    seen = ev.filter(pl.col("day") < cut).select("user_id", "product_id").unique().with_columns(pl.lit(1).alias("rep"))
    tv = tv.join(seen, on=["user_id", "product_id"], how="left")
    out = {}
    for k in ks:
        h = tv.join(top.filter(pl.col("r") <= k), on=["user_id", "product_id"], how="semi")
        out[k] = h
        print(f"  ease cut {cut} @{k}: recall {h.height/tv.height:.4f} | explore {h['rep'].is_null().sum()/tv.height:.4f}", flush=True)
    return top


if __name__ == "__main__":
    import sys
    probe(int(sys.argv[1]) if len(sys.argv) > 1 else 78)
