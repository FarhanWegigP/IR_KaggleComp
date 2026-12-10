"""Ablation fitur count mentah vs ternormalisasi (regime shift 16 Des). Sesi bb, read-only, CPU, hemat RAM.

Pakai cache v3_train_* (neg 0.15, subsampel user train) + subsampel user v3_tgt_{cut}. Model = LGB lambdarank param v3.
Arm:
  A  semua fitur (= v3)
  B  buang count mentah popularitas item/kategori
  C  count mentah diganti count / total event di jendela yang sama x1e4 (day < cut)
Watchdog: berhenti sendiri bila RAM bebas < --minfree GB.
python bb_ablate_counts.py --cuts 78,71 --frac 0.3 --trfrac 0.6 --jobs 4
Output: output/bb_ablate_counts.txt (append)
"""
import argparse
import gc
import os
import sys
import threading
import time
import numpy as np
import polars as pl
import psutil
import lightgbm as lgb

ap = argparse.ArgumentParser()
ap.add_argument("--cuts", default="78,71")
ap.add_argument("--frac", type=float, default=0.3)
ap.add_argument("--trfrac", type=float, default=0.6)
ap.add_argument("--jobs", type=int, default=4)
ap.add_argument("--arms", default="A,B,C")
ap.add_argument("--minfree", type=float, default=1.5)
a = ap.parse_args()

CACHE, OUT = "cache", "output"
TOP_N, SEED = 30, 42
TRAIN_CUTS = {71: [50, 53, 57, 60, 64], 78: [57, 60, 64, 67, 71]}
EXCL = {"user_id", "product_id", "y", "cut"}
RAW = {
    "i_buy1": ("buy", 1), "i_buy2": ("buy", 2), "i_buy3": ("buy", 3), "i_buy7": ("buy", 7), "i_buy14": ("buy", 14),
    "i_buy28": ("buy", 28), "i_click1": ("click", 1), "i_click3": ("click", 3), "i_click7": ("click", 7),
    "i_click14": ("click", 14), "i_click28": ("click", 28), "i_cart3": ("cart", 3), "i_cart7": ("cart", 7),
    "i_cart14": ("cart", 14), "i_buyers7": ("buyer", 7), "i_users7": ("user", 7), "i_buy_all": ("buy", 999),
    "i_buyers56": ("buyer", 56), "c_buy7": ("buy", 7), "c_click7": ("click", 7),
}

log = open(os.path.join(OUT, "bb_ablate_counts.txt"), "a", encoding="utf-8")


def out(s):
    print(s, flush=True)
    log.write(s + "\n"); log.flush()


def watchdog():
    while True:
        free = psutil.virtual_memory().available / 2**30
        if free < a.minfree:
            out(f"  !! WATCHDOG: RAM bebas {free:.2f} GB < {a.minfree} GB, berhenti ({time.strftime('%H:%M')})")
            log.close()
            os._exit(3)
        time.sleep(2)


threading.Thread(target=watchdog, daemon=True).start()

EV = (pl.scan_parquet("data/event_part*.parquet")
        .with_columns((pl.col("event_time") - pl.lit(np.datetime64("2024-10-01"))).dt.total_days().cast(pl.Int16).alias("day"),
                      pl.col("user_id").cast(pl.Int32), pl.col("product_id").cast(pl.Int32))
        .select("day", "user_id", "product_id", "click", "cart", "buy"))
_tot = {}


def total(cut, kind, w):
    k = (cut, kind, w)
    if k not in _tot:
        e = EV.filter((pl.col("day") < cut) & (pl.col("day") >= cut - w))
        if kind in ("buy", "click", "cart"):
            v = e.select(pl.col(kind).cast(pl.Int64).sum()).collect().item()
        elif kind == "buyer":
            v = e.filter(pl.col("buy") == 1).select(pl.col("user_id").n_unique()).collect().item()
        else:
            v = e.select(pl.col("user_id").n_unique()).collect().item()
        _tot[k] = max(float(v), 1.0)
    return _tot[k]


def week_target(cut):
    t = EV.filter((pl.col("day") >= cut) & (pl.col("day") < cut + 7) & (pl.col("buy") == 1)).select("user_id", "product_id").unique()
    h = EV.filter(pl.col("day") < cut).select("user_id").unique()
    return t.join(h, on="user_id", how="semi").collect()


def norm_exprs(cuts):
    ex = []
    for c, (kind, w) in RAW.items():
        m = {cc: 1e4 / total(cc, kind, w) for cc in cuts}
        ex.append((pl.col(c).cast(pl.Float32) * pl.col("cut").replace_strict(m, return_dtype=pl.Float32)).alias(c))
    return ex


def to_x(df, feats, arm, cuts):
    if arm == "C":
        df = df.with_columns(norm_exprs(cuts))
    return df.select(feats).to_numpy().astype(np.float32)


for vc in [int(x) for x in a.cuts.split(",")]:
    T0 = time.time()
    tv = week_target(vc)
    us = tv["user_id"].unique().sort().sample(fraction=a.frac, seed=7)
    tv = tv.filter(pl.col("user_id").is_in(us.implode()))
    schema = pl.read_parquet_schema(os.path.join(CACHE, f"v3_train_{TRAIN_CUTS[vc][0]}_0.15.parquet"))
    feats_all = [c for c in schema if c not in EXCL and not c.startswith("s_")]
    nva = pl.scan_parquet(os.path.join(CACHE, f"v3_tgt_{vc}.parquet")).filter(pl.col("user_id").is_in(us.implode())).select(pl.len()).collect().item()
    out(f"\n=== cut {vc} | val {nva:,} baris, {us.len():,} user ({a.frac:.0%}) | train user {a.trfrac:.0%} | {len(feats_all)} fitur | {time.strftime('%H:%M')}")
    res = {}
    for arm in a.arms.split(","):
        t = time.time()
        feats = [f for f in feats_all if f not in RAW] if arm == "B" else feats_all
        # ---- train (per cut dibaca, langsung jadi numpy)
        Xs, ys, gs = [], [], []
        for c in TRAIN_CUTS[vc]:
            d = pl.read_parquet(os.path.join(CACHE, f"v3_train_{c}_0.15.parquet"), columns=["user_id", "y", "cut", *feats])
            if a.trfrac < 1:
                tu = d.select("user_id").unique().sort("user_id").sample(fraction=a.trfrac, seed=11 + c)
                d = d.join(tu, on="user_id", how="semi")
            d = d.sort("user_id")
            Xs.append(to_x(d, feats, arm, [c])); ys.append(d["y"].to_numpy())
            gs.append(d.group_by("user_id", maintain_order=True).len()["len"].to_numpy())
            del d; gc.collect()
        X = np.concatenate(Xs); y = np.concatenate(ys); g = np.concatenate(gs)
        del Xs, ys, gs
        m = lgb.LGBMRanker(objective="lambdarank", lambdarank_truncation_level=TOP_N, n_estimators=1000, learning_rate=0.05,
                           num_leaves=127, min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
                           reg_lambda=2.0, random_state=SEED, verbose=-1, n_jobs=a.jobs, max_bin=255)
        m.fit(X, y, group=g)
        ntr = len(y)
        del X, y, g; gc.collect()
        # ---- predict per potongan user
        tops = []
        ul = us.to_list()
        for i in range(0, len(ul), 1500):
            chunk = pl.Series(ul[i:i + 1500], dtype=pl.Int32)
            d = (pl.scan_parquet(os.path.join(CACHE, f"v3_tgt_{vc}.parquet")).filter(pl.col("user_id").is_in(chunk.implode()))
                   .select("user_id", "product_id", "is_repeat", *[f for f in feats if f != "is_repeat"]).collect()
                   .with_columns(pl.lit(vc, pl.Int16).alias("cut")))
            s = m.predict(to_x(d, feats, arm, [vc]))
            tops.append(d.select("user_id", "product_id", "is_repeat").with_columns(pl.Series("s", s))
                          .sort("s", descending=True).group_by("user_id").head(TOP_N))
            del d; gc.collect()
        top = pl.concat(tops)
        h = tv.join(top, on=["user_id", "product_id"], how="inner")
        r = h.height / tv.height
        res[arm] = r
        imp = sorted(zip(m.booster_.feature_importance("gain"), feats), reverse=True)
        tot = sum(v for v, _ in imp)
        out(f"  arm {arm}: recall@30 {r:.4f} (repeat {(h['is_repeat']==1).sum()/tv.height:.4f} | explore {(h['is_repeat']==0).sum()/tv.height:.4f})"
            f" | train {ntr:,} | {len(feats)} fitur | {time.time()-t:.0f}s | peak-ish RSS {psutil.Process().memory_info().rss/2**30:.2f} GB"
            f" | top: " + ", ".join(f"{n}({v/tot:.1%})" for v, n in imp[:8]))
        del m; gc.collect()
    out(f"  ringkas cut {vc}: " + " | ".join(f"{k} {v:.4f} ({v-res['A']:+.4f})" for k, v in res.items()) + f" | {time.time()-T0:.0f}s")
log.close()
