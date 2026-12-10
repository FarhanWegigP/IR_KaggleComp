"""Uji H2-lanjutan: apakah ranker kurang memberi slot ke item terlaris? Sesi bb, 9 Des 2026.

Paksa top-K item terlaris global (buy 7 hari) masuk ke 30 slot tiap user, menggantikan slot dengan rank terbawah.
Hasil 9 Des (DITOLAK rata-rata, tapi tanda berlawanan antar minggu):
  cut 71: v1 K0 .4146 K3 .4128 K5 .4112 K10 .4062 K15 .3976 | v3x K0 .4156 K3 .4140 K5 .4129 K10 .4070 K15 .3991
  cut 78: v1 K0 .4048 K3 .4051 K5 .4045 K10 .4016 K15 .3957 | v3x K0 .4060 K3 .4073 K5 .4079 K10 .4046 K15 .3975
python bb_pop_force.py
"""
import numpy as np
import polars as pl

EV = (pl.scan_parquet("data/event_part*.parquet")
        .with_columns((pl.col("event_time") - pl.lit(np.datetime64("2024-10-01"))).dt.total_days().cast(pl.Int16).alias("day"),
                      pl.col("user_id").cast(pl.Int32), pl.col("product_id").cast(pl.Int32)).select("day", "user_id", "product_id", "buy"))
for c in [71, 78]:
    t = (EV.filter((pl.col("day") >= c) & (pl.col("day") < c + 7) & (pl.col("buy") == 1)).select("user_id", "product_id").unique()
           .join(EV.filter(pl.col("day") < c).select("user_id").unique(), on="user_id", how="semi").collect())
    N = t.height
    pop = (EV.filter((pl.col("day") >= c - 7) & (pl.col("day") < c) & (pl.col("buy") == 1)).group_by("product_id").len()
             .sort(["len", "product_id"], descending=[True, False]).head(30).with_row_index("pr", 1).select("product_id", "pr").collect())
    line = f"cut {c}:"
    for f, col in [("cache/phase0_pred_{c}.parquet", "s_lgb"), ("cache/v3_pred_{c}.parquet", "s_xgb")]:
        r = (pl.scan_parquet(f.format(c=c)).select("user_id", "product_id", col)
               .with_columns(pl.col(col).rank("ordinal", descending=True).over("user_id").alias("r"))
               .filter(pl.col("r") <= 60).select("user_id", "product_id", "r").collect())
        users = t.select("user_id").unique()
        res = []
        for K in [0, 3, 5, 10, 15]:
            forced = users.join(pop.filter(pl.col("pr") <= K), how="cross").with_columns(pl.lit(0).cast(r["r"].dtype).alias("r"))
            top = (pl.concat([forced.select("user_id", "product_id", "r"), r.select("user_id", "product_id", "r")])
                     .sort(["user_id", "r"]).unique(["user_id", "product_id"], keep="first")
                     .sort(["user_id", "r"]).group_by("user_id", maintain_order=True).head(30))
            res.append(f"K{K} {t.join(top, on=['user_id', 'product_id'], how='semi').height/N:.4f}")
        line += f"\n   {f.split('/')[1].split('_pred')[0]}:{col}  " + " | ".join(res)
    print(line, flush=True)
