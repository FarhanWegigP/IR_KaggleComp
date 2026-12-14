"""v9 FC: peramal permintaan item minggu depan (LightGBM regresi, item x cut harian), sbg fitur MLP (--addf fc).
Target: log1p(#pembeli item di [c, c+7)). Fitur: buy/klik/cart 1/2/3/7/14/28 hari (share), umur item, hari sejak beli terakhir,
tren kategori. Latih pada cut harian c dgn c+7 <= cut (tanpa hari sale sbg target), prediksi di cut.
python v9_fc.py probe 78    -> recall@300 sumber pop: ramalan vs ib7
python v9_fc.py feats 57,...  -> cache/{PFX}fc_{cut}.parquet (fc_s, fc_rk)
"""
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import polars as pl

import v2_pipeline as P

PFX = os.environ.get("V8PFX", "v8")
SALE = (45, 47)
EV = None


def daily():
    global EV
    if EV is None:
        ev, it = P.load()
        it = it.select("product_id", pl.when(pl.col("cat") == ">>").then(None).otherwise(pl.col("cat")).alias("cat"))
        EV = (ev.group_by("product_id", "day").agg(pl.col("user_id").n_unique().alias("nc"), pl.col("cart").sum().alias("nk"),
                                                   pl.col("buy").sum().alias("nb")).join(it, on="product_id", how="left"))
    return EV


def feats_at(c):
    d = daily()
    h = d.filter((pl.col("day") < c) & (pl.col("day") >= c - 28))
    tot = h.group_by("day").agg(pl.col("nc").sum().alias("tc"), pl.col("nb").sum().alias("tb"), pl.col("nk").sum().alias("tk"))
    h = h.join(tot, on="day")
    aggs = []
    for w in (1, 2, 3, 7, 14, 28):
        m = pl.col("day") >= c - w
        aggs += [(pl.col("nb").filter(m).sum() / max(1, w)).alias(f"b{w}"), (pl.col("nc").filter(m).sum() / max(1, w)).alias(f"c{w}"),
                 (pl.col("nk").filter(m).sum() / max(1, w)).alias(f"k{w}")]
    f = h.group_by("product_id").agg(*aggs, (c - pl.col("day").filter(pl.col("nb") > 0).max()).alias("dlb"),
                                     (c - pl.col("day").min()).alias("age28"), pl.col("cat").first())
    # skala volume pasar: rata-rata beli/hari 7 hari terakhir (semua item)
    vol = h.filter(pl.col("day") >= c - 7).select(pl.col("nb").sum() / 7).item()
    vc = h.filter(pl.col("day") >= c - 7).select(pl.col("nc").sum() / 7).item()
    f = f.with_columns(*[(pl.col(f"b{w}") / vol).alias(f"bs{w}") for w in (1, 3, 7, 28)],
                       *[(pl.col(f"c{w}") / vc).alias(f"cs{w}") for w in (1, 3, 7)],
                       (pl.col("b3") / (pl.col("b14") + 0.1)).alias("tb3_14"), (pl.col("c3") / (pl.col("c14") + 0.1)).alias("tc3_14"),
                       (pl.col("b1") / (pl.col("b7") + 0.1)).alias("tb1_7"), (pl.col("c1") / (pl.col("c7") + 0.1)).alias("tc1_7"),
                       (pl.col("b28") / (pl.col("c28") + 0.1)).alias("conv"), pl.lit(vol).alias("vol"))
    cat = f.group_by("cat").agg((pl.col("b3").sum() / (pl.col("b14").sum() + 0.1)).alias("cat_tr"), pl.col("b7").sum().alias("cat_b7"))
    f = f.join(cat, on="cat", how="left").drop("cat").with_columns(pl.col("dlb").fill_null(99))
    return f.with_columns(pl.all().exclude("product_id").cast(pl.Float32))


def target(c):
    d = daily().filter((pl.col("day") >= c) & (pl.col("day") < c + 7))
    ev, _ = P.load()
    t = ev.filter((pl.col("day") >= c) & (pl.col("day") < c + 7) & (pl.col("buy") == 1)).group_by("product_id").agg(
        pl.col("user_id").n_unique().alias("t"))
    return t


def fit(cut):
    t0 = time.time()
    cs = [c for c in range(30, cut - 6) if not (c <= SALE[1] < c + 7 or c <= SALE[0] < c + 7)]
    cs = [c for c in cs if c >= cut - 35]
    X = []
    for c in cs:
        f = feats_at(c).join(target(c), on="product_id", how="left").with_columns(pl.col("t").fill_null(0))
        X.append(f.with_columns(pl.lit(c).alias("_c")))
    X = pl.concat(X)
    cols = [c for c in X.columns if c not in ("product_id", "t", "_c")]
    # target relatif volume: log1p(t) - log(vol) agar tahan pergeseran volume
    y = np.log1p(X["t"].to_numpy()) - np.log(X["vol"].to_numpy() * 7)
    w = np.ones(len(y))
    m = lgb.train(dict(objective="regression", learning_rate=0.05, num_leaves=63, min_data_in_leaf=50, feature_fraction=0.8,
                       bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=16),
                  lgb.Dataset(X.select(cols).to_numpy(), y, weight=w), 400)
    f = feats_at(cut)
    p = m.predict(f.select(cols).to_numpy(), num_threads=16)
    out = f.select("product_id").with_columns(pl.Series("fc_s", p.astype(np.float32)))
    out = out.with_columns(pl.col("fc_s").rank("ordinal", descending=True).cast(pl.Float32).alias("fc_rk"))
    print(f"  fc fit cut {cut}: {len(cs)} cut latih, {X.height:,} baris [{time.time() - t0:.0f}s]", flush=True)
    return out, f


def probe(cut):
    out, f = fit(cut)
    tv = P.week_target(cut); N = tv.height
    ev, _ = P.load()
    seen = ev.filter(pl.col("day") < cut).select("user_id", "product_id").unique()
    tex = tv.join(seen, on=["user_id", "product_id"], how="anti")
    ib7 = f.select("product_id", pl.col("b7").rank("ordinal", descending=True).alias("rk"))
    b3 = f.select("product_id", (pl.col("b3") + 0.01 * pl.col("b7")).rank("ordinal", descending=True).alias("rk"))
    fc = out.select("product_id", pl.col("fc_rk").alias("rk"))
    for nm, r in (("ib7", ib7), ("b3", b3), ("fc", fc)):
        print(nm, " ".join(f"@{k} {tex.join(r.filter(pl.col('rk') <= k), on='product_id').height / N:.4f}" for k in (30, 100, 300, 1000)))


def feats(cuts):
    for cut in cuts:
        out, _ = fit(cut)
        cand = pl.read_parquet(P.CACHE / f"{PFX}_{cut}.parquet", columns=["user_id", "product_id"])
        d = cand.join(out, on="product_id", how="left")
        d.write_parquet(P.CACHE / f"{PFX}fc_{cut}.parquet")
        print(f"{PFX}fc {cut}: {d.height:,} baris, null {d['fc_s'].null_count() / d.height:.3f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "probe":
        probe(int(sys.argv[2]))
    else:
        feats([int(c) for c in sys.argv[2].split(",")])
