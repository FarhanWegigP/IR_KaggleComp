"""Blend skor v1 (phase0_pred) dengan v3 (v3_pred) tanpa training ulang. Sesi bb.

Kandidat = union. Skor tiap model dinormalisasi rank per user (dalam kandidat model itu);
kandidat yang tidak ada di satu model diberi 0 untuk model itu.
python bb_blend_v1v3.py --cut 78
"""
import argparse
import polars as pl
import v2_pipeline as P

ap = argparse.ArgumentParser()
ap.add_argument("--cut", type=int, default=78)
a = ap.parse_args()
cut = a.cut

v1 = pl.read_parquet(P.CACHE / f"phase0_pred_{cut}.parquet", columns=["user_id", "product_id", "s_lgb"]).rename({"s_lgb": "v1"})
v3 = pl.read_parquet(P.CACHE / f"v3_pred_{cut}.parquet")
tv = P.week_target(cut)
T = tv.height


def rn(df, col):
    # rank 1 = terbaik -> skor (1 - (rank-1)/N_user_kandidat_model), juga simpan rank mentah
    return df.with_columns(
        pl.col(col).rank("ordinal", descending=True).over("user_id").alias(f"r_{col}"),
    ).with_columns((1.0 / pl.col(f"r_{col}").cast(pl.Float64)).alias(f"inv_{col}"),
                   (1.0 - pl.col(f"r_{col}") / pl.len().over("user_id")).alias(f"n_{col}"))


v1 = rn(v1, "v1")
v3 = v3.with_columns(pl.col("s_xgb").cast(pl.Float64))
for c in ["s_xgb", "s_blend", "s_lgb"]:
    v3 = rn(v3, c)
df = v1.join(v3, on=["user_id", "product_id"], how="full", coalesce=True).fill_null(0)
df = df.join(tv.with_columns(pl.lit(1, pl.Int8).alias("y")), on=["user_id", "product_id"], how="left").with_columns(pl.col("y").fill_null(0))


def rec(expr):
    top = df.with_columns(expr.alias("z")).filter(pl.col("z").rank("ordinal", descending=True).over("user_id") <= 30)
    return top["y"].sum() / T


print(f"cut {cut}: v1 {rec(pl.col('n_v1')):.4f} | v3 xgb {rec(pl.col('n_s_xgb')):.4f} | v3 blend {rec(pl.col('n_s_blend')):.4f}")
for b in ["s_xgb", "s_blend"]:
    for w in [0.3, 0.5, 0.7]:
        r1 = rec(w * pl.col("n_v1") + (1 - w) * pl.col(f"n_{b}"))
        r2 = rec(w * pl.col("inv_v1") + (1 - w) * pl.col(f"inv_{b}"))
        print(f"  v1 w={w:.1f} + {b}: rank-norm {r1:.4f} | RRF(1/r) {r2:.4f}")
