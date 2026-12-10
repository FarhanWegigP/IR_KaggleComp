"""Evaluasi blend RRF (K=20, sama dengan v3_final.py) di cut 71 & 78, hemat RAM, + CI90 bootstrap user berpasangan.

python v4_blend.py --base "phase0_pred:s_lgb,v3k_pred:s_xgbbin,v3k_pred:s_xgb,v3k_pred:s_lgb" \
                   --cand "BASE+v4dcn_pred:s_dcn@2" --cand "v4dcn_pred:s_dcn" ...
Spec  : file_tanpa_cut:kolom[@bobot], dipisah koma. 'BASE+' = semua model base ditambah model setelahnya.
Tiap model dipotong ke top-TRUNC per user (kontribusi RRF di luar itu < w/(K+TRUNC), dampaknya diabaikan;
dicek dengan mereproduksi angka final 0,4230 / 0,4166).
"""
import argparse
import numpy as np
import polars as pl
import v2_pipeline as P

K_RRF, TRUNC = 20, 300
ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--cand", action="append", default=[])
ap.add_argument("--cuts", default="71,78")
ap.add_argument("--nboot", type=int, default=2000)
a = ap.parse_args()


def parse(spec):
    out = []
    for s in spec.split(","):
        s = s.strip()
        if s == "BASE":
            out += parse(a.base)
            continue
        f, rest = s.split(":")
        col, w = (rest.split("@") + ["1"])[:2]
        out.append((f, col, float(w)))
    return out


specs = {"BASE": parse(a.base)}
for c in a.cand:
    specs[c] = parse(c.replace("BASE+", "BASE,"))
models = sorted({(f, col) for sp in specs.values() for f, col, _ in sp})

res = {k: [] for k in specs}
per_user = {k: [] for k in specs}
tus = []
for cut in [int(c) for c in a.cuts.split(",")]:
    tv = P.week_target(cut)
    P._ev = None
    tu = tv.group_by("user_id").len().rename({"len": "t"})
    rr = {}
    for f, col in models:
        x = pl.read_parquet(P.CACHE / f"{f}_{cut}.parquet", columns=["user_id", "product_id", col])
        x = (x.with_columns(pl.col(col).cast(pl.Float64))
              .sort(["user_id", col, "product_id"], descending=[False, True, False])
              .with_columns(pl.int_range(1, pl.len() + 1).over("user_id").alias("rk"))
              .filter(pl.col("rk") <= TRUNC)
              .select("user_id", "product_id", (1.0 / (K_RRF + pl.col("rk"))).cast(pl.Float32).alias(f"{f}:{col}")))
        rr[(f, col)] = x
    d = None
    for k, x in rr.items():
        d = x if d is None else d.join(x, on=["user_id", "product_id"], how="full", coalesce=True)
    d = d.with_columns([pl.col(f"{f}:{col}").fill_null(0.0) for f, col in rr])
    d = d.join(tv.with_columns(pl.lit(1, pl.Int8).alias("y")), on=["user_id", "product_id"], how="left").with_columns(pl.col("y").fill_null(0))
    for name, sp in specs.items():
        z = sum(pl.col(f"{f}:{col}") * w for f, col, w in sp)
        top = (d.select("user_id", "product_id", "y", z.alias("z"))
                .sort(["user_id", "z", "product_id"], descending=[False, True, False])
                .group_by("user_id", maintain_order=True).head(P.TOP_N))
        hu = top.group_by("user_id").agg(pl.col("y").sum().alias("h"))
        hu = tu.join(hu, on="user_id", how="left").with_columns(pl.col("h").fill_null(0)).sort("user_id")
        res[name].append(hu["h"].sum() / tv.height)
        per_user[name].append(hu["h"].to_numpy())
    tus.append(tu.sort("user_id")["t"].to_numpy())
    del d, rr

rng = np.random.default_rng(0)
print(f"{'spec':95s} {'cut71':>7s} {'cut78':>7s} {'rata':>7s} | vs BASE  CI90 (bootstrap user, rata 2 cut)")
for name in specs:
    r = res[name]
    line = f"{name[:95]:95s} " + " ".join(f"{x:.4f}" for x in r) + f" {np.mean(r):.4f}"
    if name != "BASE":
        diffs = []
        for _ in range(a.nboot):
            ds = []
            for i in range(len(tus)):
                n = tus[i].size
                idx = rng.integers(0, n, n)
                ds.append((per_user[name][i][idx].sum() - per_user["BASE"][i][idx].sum()) / tus[i][idx].sum())
            diffs.append(np.mean(ds))
        lo, hi = np.percentile(diffs, [5, 95])
        line += f" | {np.mean(r)-np.mean(res['BASE']):+.4f}  [{lo:+.4f}, {hi:+.4f}]  P(<=0)={np.mean(np.array(diffs) <= 0):.3f}"
    print(line, flush=True)
