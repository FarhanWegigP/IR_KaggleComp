"""Porsi hari mega-sale (d45-47, 15-17 Nov) di jendela 28/56 hari tiap cut. Sesi bb, 9 Des 2026 (dasar review K2).

Hasil 9 Des (rows | buys | carts):
  cut 57-74, 28 hari: rows 0.23-0.30 | buys 0.31-0.35 | carts 0.32-0.48
  cut 78 & 85, 28 hari: 0 | 0 | 0
  56 hari, semua cut: rows ~0.16 | buys ~0.18 | carts 0.26-0.41
-> agregat level item/covis di v3b/v3k memakai riwayat tanpa d45-47 (_ihist).
python bb_sale_share.py
"""
import numpy as np
import polars as pl

ev = (pl.scan_parquet("data/event_part*.parquet")
        .with_columns((pl.col("event_time") - pl.lit(np.datetime64("2024-10-01"))).dt.total_days().cast(pl.Int16).alias("day"))
        .group_by("day").agg(pl.len().alias("rows"), pl.col("buy").cast(pl.Int64).sum().alias("buys"), pl.col("cart").cast(pl.Int64).sum().alias("carts"))
        .collect().sort("day"))


def share(cut, w, col):
    x = ev.filter((pl.col("day") < cut) & (pl.col("day") >= cut - w))
    return x.filter(pl.col("day").is_between(45, 47))[col].sum() / x[col].sum()


print("porsi hari sale d45-47 di jendela (rows | buys | carts)")
for cut in [57, 60, 64, 67, 71, 74, 78, 85]:
    print(f"  cut {cut}: 28h {share(cut,28,'rows'):.3f} | {share(cut,28,'buys'):.3f} | {share(cut,28,'carts'):.3f}   ||  "
          f"56h {share(cut,56,'rows'):.3f} | {share(cut,56,'buys'):.3f} | {share(cut,56,'carts'):.3f}")
