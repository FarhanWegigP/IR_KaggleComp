"""Uji hipotesis untuk diskusi strategi (sesi bb, read-only, ringan).

H1  Objektif: lambdarank menormalisasi per user, padahal micro-recall memberi bobot per PEMBELIAN.
    -> kalau benar, recall user ber-keranjang besar relatif lebih buruk, dan model biner tidak punya kelemahan ini.
H2  Explore vs pop: apakah hit explore model lebih dari 'top-30 terlaris global' versi explore?
H3  Minggu target mana yang mirip test? share repeat & sifat tiap minggu target.
Output: output/bb_debate1.txt
"""
import io
import numpy as np
import polars as pl
import psutil
import threading, os, time

def _wd():
    while True:
        if psutil.virtual_memory().available / 2**30 < 1.0:
            print("!! watchdog RAM < 1 GB, berhenti", flush=True); os._exit(3)
        time.sleep(2)
threading.Thread(target=_wd, daemon=True).start()

buf = io.StringIO()
def out(s=""):
    print(s, flush=True); buf.write(s + "\n")

EV = (pl.scan_parquet("data/event_part*.parquet")
        .with_columns((pl.col("event_time") - pl.lit(np.datetime64("2024-10-01"))).dt.total_days().cast(pl.Int16).alias("day"),
                      pl.col("user_id").cast(pl.Int32), pl.col("product_id").cast(pl.Int32))
        .select("day", "user_id", "product_id", "click", "cart", "buy"))

def target(cut):
    t = EV.filter((pl.col("day") >= cut) & (pl.col("day") < cut + 7) & (pl.col("buy") == 1)).select("user_id", "product_id").unique()
    h = EV.filter(pl.col("day") < cut).select("user_id", "product_id").unique()
    t = t.join(h.select("user_id").unique(), on="user_id", how="semi").collect()
    tl = t.lazy()
    rep = (h.join(tl, on=["user_id", "product_id"], how="semi").with_columns(pl.lit(1, pl.Int8).alias("rep")).collect())
    return t.join(rep, on=["user_id", "product_id"], how="left").with_columns(pl.col("rep").fill_null(0))

# ---------------- H3: sifat minggu target
out("=== H3: sifat tiap minggu target (pembeli ber-riwayat) ===")
out(f"{'cut':>4s} {'tgl':>12s} {'user':>6s} {'pairs':>6s} {'basket':>6s} {'%repeat':>7s} {'%user>=3':>8s} {'top30pop share':>14s}")
import datetime as dt
T = {}
for c in [50, 57, 64, 71, 78]:
    t = target(c); T[c] = t
    b = t.group_by("user_id").len()
    pop = (EV.filter((pl.col("day") >= c - 7) & (pl.col("day") < c) & (pl.col("buy") == 1)).group_by("product_id").len()
             .sort(["len", "product_id"], descending=[True, False]).head(30).collect())
    pshare = t.join(pop, on="product_id", how="semi").height / t.height
    out(f"{c:4d} {str(dt.date(2024,10,1)+dt.timedelta(days=c)):>12s} {b.height:6d} {t.height:6d} {t.height/b.height:6.3f} {t['rep'].mean():7.3f} {(b['len']>=3).mean():8.3f} {pshare:14.3f}")

# ---------------- H1 & H2 di cut 71 dan 78
for c in [71, 78]:
    t = T[c]; N = t.height
    out(f"\n=== cut {c}: H1 recall menurut ukuran keranjang user | H2 explore vs pop ===")
    bs = t.group_by("user_id").len().rename({"len": "bs"})
    tt = t.join(bs, on="user_id").with_columns(
        pl.when(pl.col("bs") == 1).then(pl.lit("1")).when(pl.col("bs") == 2).then(pl.lit("2"))
          .when(pl.col("bs") <= 4).then(pl.lit("3-4")).otherwise(pl.lit("5+")).alias("bsg"))
    preds = {"v1_lgb(rank)": ("cache/phase0_pred_{c}.parquet", "s_lgb"),
             "v3_lgb(rank)": ("cache/v3_pred_{c}.parquet", "s_lgb"),
             "v3_xgb(ndcg)": ("cache/v3_pred_{c}.parquet", "s_xgb")}
    hits = {}
    for k, (f, col) in preds.items():
        top = (pl.scan_parquet(f.format(c=c)).select("user_id", "product_id", col)
                 .sort([col, "product_id"], descending=[True, False]).group_by("user_id").head(30)
                 .select("user_id", "product_id").collect())
        hits[k] = top
        tt = tt.join(top.with_columns(pl.lit(1, pl.Int8).alias(k)), on=["user_id", "product_id"], how="left").with_columns(pl.col(k).fill_null(0))
    g = tt.group_by("bsg").agg(pl.len().alias("n"), pl.col("user_id").n_unique().alias("u"), *[pl.col(k).mean().alias(k) for k in preds]).sort("bsg")
    out(f"{'keranjang':>9s} {'%pairs':>7s} {'user':>6s} " + " ".join(f"{k:>13s}" for k in preds))
    for r in g.iter_rows(named=True):
        out(f"{r['bsg']:>9s} {r['n']/N:7.3f} {r['u']:6d} " + " ".join(f"{r[k]:13.4f}" for k in preds))
    # H2: pop top-30 global (buy 7 hari) sebagai prediksi
    pop = (EV.filter((pl.col("day") >= c - 7) & (pl.col("day") < c) & (pl.col("buy") == 1)).group_by("product_id").len()
             .sort(["len", "product_id"], descending=[True, False]).head(30).select("product_id").collect())
    tp = tt.join(pop.with_columns(pl.lit(1, pl.Int8).alias("pop30")), on="product_id", how="left").with_columns(pl.col("pop30").fill_null(0))
    ex = tp.filter(pl.col("rep") == 0)
    out(f"  explore pairs {ex.height/N:.3f} dari total")
    out(f"  recall explore (satuan total): pop30 {ex['pop30'].sum()/N:.4f}"
        + "".join(f" | {k} {ex[k].sum()/N:.4f}" for k in preds))
    for k in preds:
        both = ex.filter((pl.col(k) == 1) & (pl.col("pop30") == 1)).height
        only_m = ex.filter((pl.col(k) == 1) & (pl.col("pop30") == 0)).height
        only_p = ex.filter((pl.col(k) == 0) & (pl.col("pop30") == 1)).height
        out(f"  {k}: hit explore yg juga pop30 {both/N:.4f} | hanya model (personal) {only_m/N:.4f} | pop30 kena tapi model miss {only_p/N:.4f}")
    # berapa slot rata-rata model pakai untuk item pop30, dan explore non-pop
    for k in preds:
        top = hits[k].join(t.select("user_id").unique(), on="user_id", how="semi")
        sl = top.join(pop.with_columns(pl.lit(1, pl.Int8).alias("p")), on="product_id", how="left")["p"].fill_null(0).mean() * 30
        out(f"  {k}: rata-rata slot untuk item pop30 = {sl:.1f}/30")

open("output/bb_debate1.txt", "w", encoding="utf-8").write(buf.getvalue())
print("tulis output/bb_debate1.txt")
