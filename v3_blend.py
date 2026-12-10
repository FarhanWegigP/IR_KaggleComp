"""Blend RRF (reciprocal rank) beberapa prediksi validasi, union kandidat.

python v3_blend.py phase0_pred:s_lgb v3s_pred:s_xgb v3s_pred:s_xgbbin
  -> recall@30 tiap model, blend rata, dan pencarian bobot sederhana (grid) di cut 71 & 78.
"""
import itertools
import sys
import numpy as np
import polars as pl
import v2_pipeline as P

K_RRF = 20


def load(spec, cut):
    f, col = spec.split(":")
    d = pl.read_parquet(P.CACHE / f"{f}_{cut}.parquet", columns=["user_id", "product_id", col])
    return d.with_columns((1.0 / (K_RRF + pl.col(col).rank("ordinal", descending=True).over("user_id"))).cast(pl.Float32).alias(spec)).drop(col)


def recall(df, col, tv):
    top = df.select("user_id", "product_id", col).sort(col, descending=True).group_by("user_id").head(P.TOP_N)
    return tv.join(top, on=["user_id", "product_id"], how="semi").height / tv.height


def blend(specs, weights_grid=None):
    res = {}
    frames = {}
    for cut in [71, 78]:
        tv = P.week_target(cut)
        d = None
        for s in specs:
            x = load(s, cut)
            d = x if d is None else d.join(x, on=["user_id", "product_id"], how="full", coalesce=True)
        frames[cut] = (d.with_columns([pl.col(s).fill_null(0.0) for s in specs]), tv)
    grid = weights_grid or [w for w in itertools.product([0, 0.5, 1, 2], repeat=len(specs)) if sum(w) > 0]
    for w in grid:
        r = []
        for cut, (d, tv) in frames.items():
            d2 = d.with_columns(sum(pl.col(s) * wi for s, wi in zip(specs, w)).alias("b"))
            r.append(recall(d2, "b", tv))
        res[w] = r
    return res


if __name__ == "__main__":
    specs = sys.argv[1:]
    res = blend(specs)
    rows = sorted(res.items(), key=lambda kv: -np.mean(kv[1]))
    print("bobot".ljust(30), "cut71   cut78   rata")
    singles = [tuple(1 if j == i else 0 for j in range(len(specs))) for i in range(len(specs))]
    for w in singles + [tuple([1] * len(specs))]:
        if w in res:
            r = res[w]; print(str(w).ljust(30), f"{r[0]:.4f}  {r[1]:.4f}  {np.mean(r):.4f}")
    print("--- top 8 ---")
    for w, r in rows[:8]:
        print(str(w).ljust(30), f"{r[0]:.4f}  {r[1]:.4f}  {np.mean(r):.4f}")
