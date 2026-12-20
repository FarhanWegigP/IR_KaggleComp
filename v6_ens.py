"""Ensemble model NWB-2 (v6): gabung top-300 beberapa run lewat RRF, ukur recall@30 (val) atau tulis submission (test).

python v6_ens.py --cut 78 g4b g4b_s7 g4b_s11 [--k 20]
python v6_ens.py --cut 85 --out v6_ens_xxx  e1 e2 e3
"""
import argparse

import polars as pl

import v2_pipeline as P

ap = argparse.ArgumentParser()
ap.add_argument("--cut", type=int, default=78)
ap.add_argument("--k", type=float, default=20)
ap.add_argument("--out")
ap.add_argument("exps", nargs="+")
a = ap.parse_args()

d = None
for i, e in enumerate(a.exps):
    x = pl.read_parquet(P.CACHE / f"v6p_{e}_{a.cut}.parquet").select(
        "user_id", "product_id", (1.0 / (a.k + pl.col("r").cast(pl.Float64))).alias(f"z{i}"))
    d = x if d is None else d.join(x, on=["user_id", "product_id"], how="full", coalesce=True)
zc = [c for c in d.columns if c.startswith("z")]
d = d.select("user_id", "product_id", pl.sum_horizontal([pl.col(c).fill_null(0) for c in zc]).alias("s"))
top = (d.sort(["s", "product_id"], descending=[True, False]).group_by("user_id", maintain_order=True).head(300)
         .with_columns(pl.col("s").rank("ordinal", descending=True).over("user_id").cast(pl.Int16).alias("r")))

if a.cut == P.TEST_CUT:
    import v6_nwb2 as N
    top.write_parquet(P.CACHE / f"v6p_{a.out}_85.parquet")
    print("submission:", N.write_sub(top, a.out))
else:
    ev, _ = P.load()
    tv = P.week_target(a.cut)
    seen = ev.filter(pl.col("day") < a.cut).select("user_id", "product_id").unique().with_columns(pl.lit(1).alias("rep"))
    tv = tv.join(seen, on=["user_id", "product_id"], how="left")
    h = tv.join(top, on=["user_id", "product_id"], how="inner")
    n = tv.height
    for kk in (30, 100, 300):
        hk = h.filter(pl.col("r") <= kk)
        print(f"ens {'+'.join(a.exps)} cut {a.cut} @{kk}: {hk.height/n:.4f} (rep {hk['rep'].is_not_null().sum()/n:.4f} "
              f"exp {hk['rep'].is_null().sum()/n:.4f})")
    if a.out:
        top.write_parquet(P.CACHE / f"v6p_{a.out}_{a.cut}.parquet")
