"""v9: blend FINAL7 dengan bobot per segmen user (jumlah riwayat event). Setel di cut A, uji di cut B.
Kelompok sumber: GBDT/riwayat, NWB, MLP. Pengali per kelompok per segmen dari grid kecil.
python v9_segblend.py"""
import itertools, time
import numpy as np, polars as pl
import v2_pipeline as P, v4_lib as L

SRC = ["v1", "e1b", "e1x", "e3b", "e3x", "e5", "nwb", "f2c", "h1x", "mens", "c1", "wb", "g1", "g2", "rk"]
W7 = np.array([3, 1, 1, 1, 1, 1, 2, 2, 2, 8, 16, 16, 6, 6, 8], dtype=np.float64)
GRP = {"gbdt": [0, 1, 2, 3, 4, 5, 7, 8, 12, 13], "nwb": [6], "mlp": [9, 10, 11, 14]}
MULT = [0.5, 0.7, 1.0, 1.4, 2.0]


def sources(cut):
    S = lambda n, col="s": pl.read_parquet(P.CACHE / f"{n}_{cut}.parquet", columns=["user_id", "product_id", col]).rename({col: "s"})
    nwb = L.rrf([(P.CACHE / f"v6p_{m}_{cut}.parquet", "s", 1) for m in ("h11", "g12", "g5", "g4a")], k=20)
    return [S("phase0_pred", "s_lgb"), S("v4p_e1_xgbbin"), S("v4p_e1_xgb"), S("v4p_e3_xgbbin"), S("v4p_e3_xgb"), S("v4p_e5_lgbnn"),
            nwb, S("v4p_v8f2c_xgbbin"), S("v4p_h1_xgb"), S("v8p_mens"), S("v8p_c1ens"), S("v8p_wbens"), S("v8p_g1"), S("v8p_g2"),
            S("v8p_x_ranklw")]


class Cut:
    def __init__(self, cut):
        d = None
        for i, x in enumerate(sources(cut)):
            x = (x.with_columns(pl.col("s").rank("ordinal", descending=True).over("user_id").alias(f"r{i}"))
                  .filter(pl.col(f"r{i}") <= 300).select("user_id", "product_id", pl.col(f"r{i}").cast(pl.Float32)))
            d = x if d is None else d.join(x, on=["user_id", "product_id"], how="full", coalesce=True)
        tv = P.week_target(cut).with_columns(pl.lit(1, pl.Int8).alias("y"))
        d = d.join(tv, on=["user_id", "product_id"], how="left").with_columns(pl.col("y").fill_null(0)).sort("user_id")
        un = pl.read_parquet(P.CACHE / f"v8_{cut}.parquet", columns=["user_id", "u_log_n"]).unique("user_id")
        d = d.join(un, on="user_id", how="left").with_columns(pl.col("u_log_n").fill_null(0))
        n = np.expm1(d["u_log_n"].to_numpy())
        self.seg = np.where(n <= 3, 0, np.where(n <= 15, 1, 2))        # 0: ≤3 event, 1: 4–15, 2: >15
        self.R = np.nan_to_num(1.0 / (20 + d.select([f"r{i}" for i in range(len(SRC))]).to_numpy().astype(np.float32)), nan=0.0)
        self.y = d["y"].to_numpy()
        uid = d["user_id"].to_numpy()
        self.ustart = np.r_[0, np.flatnonzero(np.diff(uid)) + 1]
        self.uidx = np.repeat(np.arange(len(self.ustart)), np.diff(np.r_[self.ustart, len(uid)]))
        self.ntot = tv.height
        self.sub = {}
        for g in range(3):
            m = self.seg == g
            u = self.uidx[m]
            st = np.r_[0, np.flatnonzero(np.diff(u)) + 1]
            self.sub[g] = (self.R[m], self.y[m], st, np.repeat(np.arange(len(st)), np.diff(np.r_[st, len(u)])))

    def hits(self, g, w):
        R, y, st, ui = self.sub[g]
        s = R @ w
        o = np.lexsort((-s, ui))
        pos = np.arange(len(o)) - st[ui[o]]
        return y[o][pos < 30].sum()


def wvec(m):
    w = W7.copy()
    for (name, idx), f in zip(GRP.items(), m):
        w[idx] *= f
    return w


if __name__ == "__main__":
    t0 = time.time()
    C = {c: Cut(c) for c in (71, 78)}
    print(f"muat {time.time() - t0:.0f}s", flush=True)
    for c in (71, 78):
        base = sum(C[c].hits(g, W7) for g in range(3))
        print(f"cut {c}: FINAL7 {base / C[c].ntot:.4f} | pembelian per segmen " +
              " ".join(f"s{g}={C[c].y[C[c].seg == g].sum() / C[c].ntot:.2f}" for g in range(3)), flush=True)
    for a, b in ((71, 78), (78, 71)):
        best = {}
        for g in range(3):
            sc = {m: C[a].hits(g, wvec(m)) for m in itertools.product(MULT, repeat=3)}
            best[g] = max(sc, key=sc.get)
            print(f"  setel {a} seg {g}: terbaik {best[g]} (+{sc[best[g]] - sc[(1.0, 1.0, 1.0)]} hit)", flush=True)
        ra = sum(C[a].hits(g, wvec(best[g])) for g in range(3)) / C[a].ntot
        rb = sum(C[b].hits(g, wvec(best[g])) for g in range(3)) / C[b].ntot
        fb = sum(C[b].hits(g, W7) for g in range(3)) / C[b].ntot
        print(f"setel di {a}: {ra:.4f} -> uji di {b}: {rb:.4f} (FINAL7 {fb:.4f}, delta {rb - fb:+.4f})", flush=True)
