"""v9 STACK2: stacking temporal multi-cut. Basis = prediksi out-of-time (v8p_{tag}_{cut}, latih hanya pada cut < cut-7).
Tahap 2 = XGB rank:ndcg pada [skor + peringkat tiap basis, jumlah basis yg memuat item, fitur kunci v8], dilatih di
BEBERAPA cut (c+7 <= cut val), lalu prediksi cut val. Bandingkan dengan RRF basis yang sama.
python v9_stack2.py sa,sb,sc 71,78[,85]
"""
import sys
import time

import numpy as np
import polars as pl
import xgboost as xgb

import v2_pipeline as P
import v4_lib as L

BASES = sys.argv[1].split(",")
VALS = [int(c) for c in sys.argv[2].split(",")]
POOL = [64, 67, 71, 74, 78]
KEYF = ["is_rep", "r_inv_age", "r_log_n", "r_pend", "r_inv_cart", "r_bought", "ib1", "ib7", "ic3", "cv_dec", "cb_dec",
        "u_log_n", "u_log_age", "u_bought", "i_log_age", "p_dist"]


def fname(b, c):
    for f in (f"v8p_{b}lw_{c}", f"v8p_{b}_{c}"):
        if (P.CACHE / f"{f}.parquet").exists():
            return P.CACHE / f"{f}.parquet"
    raise FileNotFoundError(f"{b} {c}")


def load(c):
    d = None
    for b in BASES:
        x = (pl.read_parquet(fname(b, c), columns=["user_id", "product_id", "s"])
               .with_columns(pl.col("s").rank("ordinal", descending=True).over("user_id").cast(pl.Float32).alias(f"rk_{b}"),
                             ((pl.col("s") - pl.col("s").mean().over("user_id")) / (pl.col("s").std().over("user_id") + 1e-6))
                             .cast(pl.Float32).alias(f"z_{b}"))
               .select("user_id", "product_id", f"rk_{b}", f"z_{b}"))
        d = x if d is None else d.join(x, on=["user_id", "product_id"], how="full", coalesce=True)
    rk = [f"rk_{b}" for b in BASES]
    d = d.with_columns(pl.sum_horizontal([pl.col(r).is_not_null().cast(pl.Int8) for r in rk]).alias("nb"),
                       *[pl.col(r).fill_null(400.0) for r in rk],
                       pl.min_horizontal([pl.col(r).fill_null(400.0) for r in rk]).alias("rk_min"),
                       sum(1.0 / (20 + pl.col(r).fill_null(400.0)) for r in rk).alias("rrf"))
    f = pl.read_parquet(P.CACHE / f"v8_{c}.parquet", columns=["user_id", "product_id"] + KEYF)
    d = d.join(f, on=["user_id", "product_id"], how="left")
    if c < P.TEST_CUT:
        t = P.week_target(c).with_columns(pl.lit(1, pl.Int8).alias("y"))
        d = d.join(t, on=["user_id", "product_id"], how="left").with_columns(pl.col("y").fill_null(0))
    return d.sort("user_id", "product_id")


def recall(d, s, c):
    T = P.week_target(c)
    top = d.select("user_id", "product_id").with_columns(pl.Series("s", s)).sort(["user_id", "s"], descending=[False, True]) \
           .group_by("user_id", maintain_order=True).head(30)
    return top.join(T, on=["user_id", "product_id"], how="semi").height / T.height


cache = {}
for v in VALS:
    t0 = time.time()
    trc = [c for c in POOL if c + 7 <= v]
    tr = []
    for c in trc:
        d = cache.setdefault(c, load(c))
        pos = d.filter(pl.col("y") == 1)["user_id"].unique()
        tr.append(d.filter(pl.col("user_id").is_in(pos.implode())).with_columns(pl.lit(c, pl.Int16).alias("cut")))
    tr = pl.concat(tr).sort("cut", "user_id")
    feats = [c for c in tr.columns if c not in ("user_id", "product_id", "y", "cut")]
    dtr = xgb.DMatrix(tr.select(feats).to_numpy().astype(np.float32), tr["y"].to_numpy())
    dtr.set_group(tr.group_by(["cut", "user_id"], maintain_order=True).len()["len"].to_numpy())
    prm = dict(tree_method="hist", device="cuda", objective="rank:ndcg", eval_metric="ndcg@30", lambdarank_pair_method="topk",
               lambdarank_num_pair_per_sample=30, learning_rate=0.05, max_depth=6, min_child_weight=20, subsample=0.8,
               colsample_bytree=0.8, reg_lambda=5.0)
    bst = xgb.train(prm, dtr, 600)
    va = cache.setdefault(v, load(v))
    s = bst.predict(xgb.DMatrix(va.select(feats).to_numpy().astype(np.float32)))
    out = va.select("user_id", "product_id").with_columns(pl.Series("s", s.astype(np.float32)))
    out.with_columns(pl.col("s").rank("ordinal", descending=True).over("user_id").alias("r")).filter(pl.col("r") <= 300).drop("r") \
       .write_parquet(P.CACHE / f"v8p_stk_{'_'.join(BASES)}_{v}.parquet")
    if v < P.TEST_CUT:
        base = {b: recall(va, -va[f"rk_{b}"].to_numpy(), v) for b in BASES}
        print(f"cut {v}: latih tahap-2 {trc} | basis {base} | RRF {recall(va, va['rrf'].to_numpy(), v):.4f} | "
              f"STACK {recall(va, s, v):.4f} [{time.time() - t0:.0f}s]", flush=True)
    else:
        print(f"cut {v}: prediksi test disimpan", flush=True)
