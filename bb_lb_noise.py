"""Seberapa besar noise public LB (20% user)? Bootstrap dari validasi. Sesi bb, 9 Des 2026.

(1) sd recall pada subset acak 20% user (ukuran = 20% dari 13.089 user test), per cut, model v1 (phase0).
(2) sd SELISIH berpasangan v1 vs blend RRF v1+v3 pada subset yang sama -> seberapa sering LB menunjukkan arah terbalik.
Hasil 9 Des: public sd 0.0082 (cut 71) / 0.0086 (cut 78); selisih berpasangan sd 0.0024, CI90 +0.0003..+0.0086.
python bb_lb_noise.py
"""
import numpy as np
import polars as pl
import v2_pipeline as P

rng = np.random.default_rng(0)
K_PUB = int(0.2 * 13089)

# (1) noise absolut
for c in [71, 78]:
    tv = P.week_target(c)
    v1 = pl.read_parquet(P.CACHE / f"phase0_pred_{c}.parquet", columns=["user_id", "product_id", "pred_rank"]).filter(pl.col("pred_rank") <= 30)
    u = (tv.join(v1.select("user_id", "product_id", pl.lit(1).alias("h")), on=["user_id", "product_id"], how="left")
           .with_columns(pl.col("h").fill_null(0)).group_by("user_id").agg(pl.len().alias("t"), pl.col("h").sum().alias("h")))
    t = u["t"].to_numpy().astype(np.int64); h = u["h"].to_numpy().astype(np.int64); n = len(t)
    rs = np.array([h[i].sum() / t[i].sum() for i in (rng.choice(n, K_PUB, replace=False) for _ in range(4000))])
    print(f"cut {c}: full {h.sum()/t.sum():.4f} | public-20% sd {rs.std():.4f} (90% CI {np.quantile(rs,.05):.4f}-{np.quantile(rs,.95):.4f})")

# (2) selisih berpasangan v1 vs RRF(v1 + v3 s_blend), cut 78
c = 78
tv = P.week_target(c)
v1 = pl.read_parquet(P.CACHE / f"phase0_pred_{c}.parquet", columns=["user_id", "product_id", "s_lgb"]).rename({"s_lgb": "a"})
v3 = pl.read_parquet(P.CACHE / f"v3_pred_{c}.parquet", columns=["user_id", "product_id", "s_blend"]).rename({"s_blend": "b"})
v1 = v1.with_columns(pl.col("a").rank("ordinal", descending=True).over("user_id").alias("ra"))
v3 = v3.with_columns(pl.col("b").rank("ordinal", descending=True).over("user_id").alias("rb"))
df = v1.join(v3, on=["user_id", "product_id"], how="full", coalesce=True)
df = df.with_columns((0.5 / pl.col("ra").fill_null(10**6) + 0.5 / pl.col("rb").fill_null(10**6)).alias("z"))
top = lambda col, desc: df.filter(pl.col(col).rank("ordinal", descending=desc).over("user_id") <= 30).select("user_id", "product_id")
u = tv.group_by("user_id").len().rename({"len": "t"})
for name, col, desc in [("v1", "ra", False), ("rrf", "z", True)]:
    h = tv.join(top(col, desc), on=["user_id", "product_id"], how="semi").group_by("user_id").len().rename({"len": name})
    u = u.join(h, on="user_id", how="left")
u = u.fill_null(0)
t = u["t"].to_numpy().astype(np.int64); a = u["v1"].to_numpy().astype(np.int64); b = u["rrf"].to_numpy().astype(np.int64); n = len(t)
d = np.array([(b[i].sum() - a[i].sum()) / t[i].sum() for i in (rng.choice(n, K_PUB, replace=False) for _ in range(4000))])
print(f"full: v1 {a.sum()/t.sum():.4f} rrf {b.sum()/t.sum():.4f} diff {(b.sum()-a.sum())/t.sum():+.4f}")
print(f"paired diff public-20%: sd {d.std():.4f}, P(diff<=0) {np.mean(d<=0):.3f}, 90% CI {np.quantile(d,.05):+.4f}..{np.quantile(d,.95):+.4f}")
