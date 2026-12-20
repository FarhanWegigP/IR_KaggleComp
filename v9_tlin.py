"""v9 TLIN: regresi linear item-item temporal "riwayat 28 hari -> beli 7 hari berikutnya" (closed form, ala EASE
(Steck 2019, DOI 10.1145/3308558.3313710) tapi asimetris dan berwaktu, mirip SLIM/linear NBR).
Per cut: anchor t = cut-7, cut-14, ..., cut-7*A (target [t, t+7) selalu < cut -> aman).
  X_t = bobot riwayat user di [t-28, t): (1 + 2 cart + 3 buy) / (1 + (t-day)/7)
  Y_t = beli di [t, t+7)
  B = (sum X^T X + lam I)^-1 (sum X^T Y)
Skor user di cut: x_u(cut) @ B.  Fitur: tl_s, tl_rel, tl_rk.
python v9_tlin.py probe 78            -> recall @30/100 (λ grid)
V8PFX=v8 python v9_tlin.py feats 57,60,...  -> cache/{PFX}t_{cut}.parquet
"""
import gc, os, sys, time
import numpy as np, polars as pl, scipy.sparse as sp, torch
import v2_pipeline as P, v3_build as B

CFG = dict(n_items=20000, lam=float(os.environ.get("TL_LAM", 100)), hist=28, anchors=5)
DEV = "cuda"


def _xw(h, t):
    return (h.filter((pl.col("day") >= t - CFG["hist"]) & (pl.col("day") < t))
             .group_by("user_id", "j").agg(((1 + 2 * pl.col("cart") + 3 * pl.col("buy")) / (1 + (t - pl.col("day")) / 7.0)).sum().alias("w")))


def fit(cut, lam=None):
    lam = lam or CFG["lam"]
    p = P.CACHE / f"tlin_{cut}_{CFG['n_items']}_{int(lam)}.npy"
    h = B._ihist(cut)
    items = (h.filter(pl.col("day") >= cut - 56).select("user_id", "product_id").unique().group_by("product_id").len()
              .sort(["len", "product_id"], descending=[True, False]).head(CFG["n_items"])
              .select("product_id").with_row_index("j").with_columns(pl.col("j").cast(pl.Int32)))
    if p.exists():
        return items, np.load(p)
    t0 = time.time()
    h = h.join(items, on="product_id")
    n = items.height
    G = torch.zeros(n, n, device=DEV); R = torch.zeros(n, n, device=DEV)
    for a in range(1, CFG["anchors"] + 1):
        t = cut - 7 * a
        x = _xw(h, t)
        y = h.filter((pl.col("day") >= t) & (pl.col("day") < t + 7) & (pl.col("buy") == 1)).select("user_id", "j").unique()
        u = x.select("user_id").unique().with_row_index("i").with_columns(pl.col("i").cast(pl.Int32))
        x = x.join(u, on="user_id"); y = y.join(u, on="user_id")
        X = sp.csr_matrix((x["w"].to_numpy().astype(np.float32), (x["i"].to_numpy(), x["j"].to_numpy())), shape=(u.height, n))
        Y = sp.csr_matrix((np.ones(y.height, np.float32), (y["i"].to_numpy(), y["j"].to_numpy())), shape=(u.height, n))
        G += torch.from_numpy((X.T @ X).toarray()).to(DEV)
        R += torch.from_numpy((X.T @ Y).toarray()).to(DEV)
        del X, Y; gc.collect()
    G.diagonal().add_(lam)
    Bm = torch.linalg.solve(G, R).cpu().numpy().astype(np.float32)
    del G, R; torch.cuda.empty_cache()
    np.save(p, Bm)
    print(f"  tlin cut {cut} lam {lam:.0f}: {n} item ({time.time() - t0:.0f}s)", flush=True)
    return items, Bm


def scores_iter(cut, users, items, Bm):
    ev, _ = P.load()
    h = ev.filter(pl.col("day") < cut).join(pl.DataFrame({"user_id": users.cast(pl.Int32).unique()}), on="user_id", how="semi").join(items, on="product_id")
    uh = _xw(h, cut)
    uids = uh["user_id"].unique().sort()
    um = pl.DataFrame({"user_id": uids, "i": np.arange(len(uids), dtype=np.int32)})
    uh = uh.join(um, on="user_id")
    X = sp.csr_matrix((uh["w"].to_numpy().astype(np.float32), (uh["i"].to_numpy(), uh["j"].to_numpy())), shape=(len(uids), items.height))
    Bt = torch.from_numpy(Bm).to(DEV)
    for i in range(0, X.shape[0], 4096):
        yield uids[i:i + 4096], torch.from_numpy(X[i:i + 4096].toarray()).to(DEV) @ Bt
    del Bt; torch.cuda.empty_cache()


@torch.no_grad()
def probe(cut):
    tv = P.week_target(cut)
    ev, _ = P.load()
    seen = ev.filter(pl.col("day") < cut).select("user_id", "product_id").unique().with_columns(pl.lit(1).alias("rep"))
    tv = tv.join(seen, on=["user_id", "product_id"], how="left")
    for lam in [float(x) for x in os.environ.get("TL_GRID", "30,100,300,1000").split(",")]:
        items, Bm = fit(cut, lam)
        ru, rj = [], []
        for uid, S in scores_iter(cut, tv["user_id"].unique(), items, Bm):
            ix = torch.topk(S, 100, dim=1).indices.cpu().numpy()
            ru.append(np.repeat(uid.to_numpy(), 100)); rj.append(ix.ravel())
        top = (pl.DataFrame({"user_id": np.concatenate(ru).astype(np.int32), "j": np.concatenate(rj).astype(np.int32)})
                 .with_columns(pl.int_range(1, pl.len() + 1).over("user_id").alias("r")).join(items, on="j"))
        msg = []
        for k in (30, 100):
            hh = tv.join(top.filter(pl.col("r") <= k), on=["user_id", "product_id"], how="semi")
            msg.append(f"@{k} {hh.height / tv.height:.4f} (explore {hh['rep'].is_null().sum() / tv.height:.4f})")
        print(f"tlin cut {cut} lam {lam}: " + " | ".join(msg), flush=True)


@torch.no_grad()
def feats(cuts):
    pfx = os.environ.get("V8PFX", "v8")
    for cut in cuts:
        out = P.CACHE / f"{pfx}t_{cut}.parquet"
        if out.exists():
            continue
        t0 = time.time()
        keys = pl.read_parquet(P.CACHE / f"{pfx}_{cut}.parquet", columns=["user_id", "product_id"])
        items, Bm = fit(cut)
        parts = []
        for uid, S in scores_iter(cut, keys["user_id"].unique(), items, Bm):
            sub = (keys.join(pl.DataFrame({"user_id": uid}), on="user_id", how="semi").join(items, on="product_id", how="left")
                       .join(pl.DataFrame({"user_id": uid, "i": np.arange(len(uid), dtype=np.int32)}), on="user_id"))
            ok = sub["j"].is_not_null().to_numpy()
            vals = np.full(sub.height, np.nan, np.float32)
            rk = np.full(sub.height, np.nan, np.float32)
            if ok.any():
                ii = torch.from_numpy(sub["i"].to_numpy()[ok].astype(np.int64)).to(DEV)
                jj = torch.from_numpy(sub["j"].to_numpy()[ok].astype(np.int64)).to(DEV)
                v = S[ii, jj]
                vals[ok] = v.cpu().numpy()
                r = torch.empty_like(v)
                for c0 in range(0, len(v), 16384):                                   # peringkat di antara semua item, per potongan
                    r[c0:c0 + 16384] = ((S[ii[c0:c0 + 16384]] > v[c0:c0 + 16384, None]).sum(1) + 1).float()
                rk[ok] = r.cpu().numpy()
            mx = S.max(1).values.clamp(min=1e-6).cpu().numpy()
            parts.append(sub.select("user_id", "product_id").with_columns(
                pl.Series("tl_s", vals), pl.Series("tl_rel", vals / mx[sub["i"].to_numpy()]), pl.Series("tl_rk", rk)))
        f = keys.join(pl.concat(parts), on=["user_id", "product_id"], how="left")
        f.write_parquet(out)
        print(f"{pfx}t {cut}: {f.height:,} baris, null {f['tl_s'].is_null().mean():.3f} [{time.time() - t0:.0f}s]", flush=True)
        gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    if sys.argv[1] == "probe":
        probe(int(sys.argv[2]))
    else:
        feats([int(c) for c in sys.argv[2].split(",")])


@torch.no_grad()
def pair_feats(cut, keys):
    """TLIN untuk pasangan (user_id, product_id) mana pun -> DataFrame keys + tl_s, tl_rel, tl_rk."""
    keys = keys.select("user_id", "product_id")
    items, Bm = fit(cut)
    parts = []
    for uid, S in scores_iter(cut, keys["user_id"].unique(), items, Bm):
        sub = (keys.join(pl.DataFrame({"user_id": uid}), on="user_id", how="semi").join(items, on="product_id", how="left")
                   .join(pl.DataFrame({"user_id": uid, "i": np.arange(len(uid), dtype=np.int32)}), on="user_id"))
        ok = sub["j"].is_not_null().to_numpy()
        vals = np.full(sub.height, np.nan, np.float32); rk = vals.copy()
        if ok.any():
            ii = torch.from_numpy(sub["i"].to_numpy()[ok].astype(np.int64)).to(DEV)
            jj = torch.from_numpy(sub["j"].to_numpy()[ok].astype(np.int64)).to(DEV)
            v = S[ii, jj]; vals[ok] = v.cpu().numpy()
            r = torch.empty_like(v)
            for c0 in range(0, len(v), 16384):
                r[c0:c0 + 16384] = ((S[ii[c0:c0 + 16384]] > v[c0:c0 + 16384, None]).sum(1) + 1).float()
            rk[ok] = r.cpu().numpy()
        mx = S.max(1).values.clamp(min=1e-6).cpu().numpy()
        parts.append(sub.select("user_id", "product_id").with_columns(
            pl.Series("tl_s", vals), pl.Series("tl_rel", vals / mx[sub["i"].to_numpy()]), pl.Series("tl_rk", rk)))
    return keys.join(pl.concat(parts), on=["user_id", "product_id"], how="left")
