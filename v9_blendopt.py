"""v9: optimasi bobot blend RRF (+ k) dengan CMA-ES, uji silang antar cut.

Setel di cut A -> uji di cut B (dan sebaliknya). Hanya dipakai kalau kenaikan bertahan di cut yang tidak disetel.
python v9_blendopt.py [trials]
"""
import sys
import time

import numpy as np
import polars as pl

import v2_pipeline as P
import v4_lib as L

TR = int(sys.argv[1]) if len(sys.argv) > 1 else 150
SRC = ["v1", "e1b", "e1x", "e3b", "e3x", "e5", "nwb", "f2c", "h1x", "mens", "c1", "w1"]
W6 = np.array([3, 1, 1, 1, 1, 1, 2, 2, 2, 8, 16, 16], dtype=np.float64)   # bobot FINAL6


def sources(cut):
    S = lambda n, col="s": pl.read_parquet(P.CACHE / f"{n}_{cut}.parquet", columns=["user_id", "product_id", col]).rename({col: "s"})
    nwb = L.rrf([(P.CACHE / f"v6p_{m}_{cut}.parquet", "s", 1) for m in ("h11", "g12", "g5", "g4a")], k=20)
    return [S("phase0_pred", "s_lgb"), S("v4p_e1_xgbbin"), S("v4p_e1_xgb"), S("v4p_e3_xgbbin"), S("v4p_e3_xgb"), S("v4p_e5_lgbnn"),
            nwb, S("v4p_v8f2c_xgbbin"), S("v4p_h1_xgb"), S("v8p_mens"), S("v8p_c1ens"), S("v8p_w1ens")]


class Cut:
    def __init__(self, cut):
        d = None
        for i, x in enumerate(sources(cut)):
            x = (x.with_columns(pl.col("s").rank("ordinal", descending=True).over("user_id").alias(f"r{i}"))
                  .filter(pl.col(f"r{i}") <= 300).select("user_id", "product_id", pl.col(f"r{i}").cast(pl.Float32)))
            d = x if d is None else d.join(x, on=["user_id", "product_id"], how="full", coalesce=True)
        tv = P.week_target(cut).with_columns(pl.lit(1, pl.Int8).alias("y"))
        d = d.join(tv, on=["user_id", "product_id"], how="left").with_columns(pl.col("y").fill_null(0)).sort("user_id")
        self.R = d.select([f"r{i}" for i in range(len(SRC))]).to_numpy().astype(np.float32)   # NaN = tidak ada
        self.y = d["y"].to_numpy()
        uid = d["user_id"].to_numpy()
        self.ustart = np.r_[0, np.flatnonzero(np.diff(uid)) + 1]
        self.uidx = np.repeat(np.arange(len(self.ustart)), np.diff(np.r_[self.ustart, len(uid)]))
        self.ntot = tv.height
        self.inv = {}

    def recall(self, w, k):
        if k not in self.inv:
            self.inv[k] = np.nan_to_num(1.0 / (k + self.R), nan=0.0)
        s = self.inv[k] @ w
        o = np.lexsort((-s, self.uidx))
        pos = np.arange(len(o)) - self.ustart[self.uidx[o]]
        return self.y[o][pos < 30].sum() / self.ntot


def opt(c, trials, seed=0):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    def obj(t):
        w = np.array([t.suggest_float(n, 0.0, 40.0) for n in SRC])
        k = t.suggest_categorical("k", [5, 10, 20, 40, 60])
        return c.recall(w, k)
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    st.enqueue_trial({**{n: float(v) for n, v in zip(SRC, W6)}, "k": 20})
    st.optimize(obj, n_trials=trials)
    p = st.best_params
    return np.array([p[n] for n in SRC]), p["k"], st.best_value


t0 = time.time()
C = {cut: Cut(cut) for cut in (71, 78)}
print(f"muat {time.time()-t0:.0f}s | FINAL6: 71 {C[71].recall(W6, 20):.4f} 78 {C[78].recall(W6, 20):.4f}", flush=True)
for a, b in ((71, 78), (78, 71)):
    w, k, best = opt(C[a], TR)
    print(f"setel di {a}: {best:.4f} (FINAL6 {C[a].recall(W6, 20):.4f}) -> uji di {b}: {C[b].recall(w, k):.4f} (FINAL6 {C[b].recall(W6, 20):.4f}) | k={k} "
          f"| w=" + " ".join(f"{n}:{v:.1f}" for n, v in zip(SRC, w)), flush=True)
# k saja (bobot FINAL6)
for k in (5, 10, 20, 40, 60):
    print(f"k={k}: 71 {C[71].recall(W6, k):.4f} 78 {C[78].recall(W6, k):.4f}", flush=True)
