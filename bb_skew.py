"""Cek silang independen: apakah perilaku blend final di TEST (cut 85) menyimpang dari VAL (cut 78)? Sesi bb, read-only.

Blend final = RRF K=20 (bobot rata) dari v1 (phase0/v2base LGB) + v3k xgbbin + xgb + lgb.
Dibandingkan: komposisi top-30 & distribusi kandidat, KESELURUHAN dan PER SEGMEN u_age
(user test lebih 'recent', jadi beda komposisi user itu wajar; yang dicari = beda DI DALAM segmen).
python bb_skew.py
Output: output/bb_skew.txt
"""
import os
import threading
import time
import numpy as np
import polars as pl
import psutil

KR = 20.0


def _wd():
    while True:
        if psutil.virtual_memory().available / 2**30 < 1.2:
            print("!! watchdog RAM < 1.2 GB, berhenti", flush=True); os._exit(3)
        time.sleep(2)


threading.Thread(target=_wd, daemon=True).start()
log = open("output/bb_skew.txt", "w", encoding="utf-8")


def out(s=""):
    print(s, flush=True); log.write(s + "\n"); log.flush()


FEAT = ["user_id", "product_id", "is_repeat", "nsrc", "gp_r", "sas_r", "knn_r", "sas_logp", "knn_rel", "u_age"]


def rrf(df, cols):
    return df.with_columns(pl.sum_horizontal([1.0 / (KR + pl.col(c).rank("ordinal", descending=True).over("user_id")) for c in cols]).alias("z"))


def build(name, frame, v3scores, v3cols, v1file, v1col):
    f = pl.read_parquet(frame, columns=FEAT)
    s = pl.read_parquet(v3scores, columns=["user_id", "product_id", *v3cols])
    v = pl.read_parquet(v1file, columns=["user_id", "product_id", v1col]).rename({v1col: "v1"})
    d = s.join(v, on=["user_id", "product_id"], how="full", coalesce=True)
    # RRF: item yang tidak ada di satu model -> kontribusi 0 dari model itu
    parts = []
    for c in [*v3cols, "v1"]:
        parts.append(pl.when(pl.col(c).is_not_null()).then(1.0 / (KR + pl.col(c).rank("ordinal", descending=True).over("user_id"))).otherwise(0.0))
    d = d.with_columns(pl.sum_horizontal(parts).alias("z"))
    top = (d.sort(["user_id", "z", "product_id"], descending=[False, True, False]).group_by("user_id", maintain_order=True).head(30)
             .select("user_id", "product_id", pl.col("v1").is_not_null().alias("in_v1"), pl.col(v3cols[0]).is_not_null().alias("in_v3k")))
    top = top.join(f, on=["user_id", "product_id"], how="left")
    ua = f.group_by("user_id").agg(pl.col("u_age").first())
    top = top.drop("u_age").join(ua, on="user_id", how="left")
    cand = f.group_by("user_id").agg(pl.len().alias("ncand"), pl.col("sas_logp").median().alias("c_sas"), pl.col("knn_rel").median().alias("c_knn"),
                                     pl.col("nsrc").mean().alias("c_nsrc"), pl.col("is_repeat").sum().alias("c_rep"))
    del f, s, v, d
    return top, cand


def seg(df):
    return df.with_columns(pl.when(pl.col("u_age") <= 1).then(pl.lit("a age<=1")).when(pl.col("u_age") <= 6).then(pl.lit("b age2-6"))
                             .when(pl.col("u_age") <= 14).then(pl.lit("c age7-14")).otherwise(pl.lit("d age>=15")).alias("seg"))


def summarize(top, cand):
    g = seg(top).group_by("user_id").agg(
        pl.col("seg").first(), pl.len().alias("n"), pl.col("is_repeat").fill_null(0).sum().alias("rep"),
        (pl.col("gp_r").fill_null(9999) <= 30).sum().alias("gp30"), (pl.col("gp_r").is_not_null()).sum().alias("gp_any"),
        pl.col("sas_r").is_not_null().sum().alias("sas"), pl.col("knn_r").is_not_null().sum().alias("knn"),
        pl.col("nsrc").mean().alias("nsrc"), pl.col("sas_logp").median().alias("logp"), pl.col("knn_rel").median().alias("knnrel"),
        (~pl.col("in_v3k")).sum().alias("v1only"), (~pl.col("in_v1")).sum().alias("v3konly"))
    return g.join(cand, on="user_id", how="left")


V = build("val78", "cache/v3k_tgt_78.parquet", "cache/v3k_pred_78.parquet", ["s_xgbbin", "s_xgb", "s_lgb"],
          "cache/phase0_pred_78.parquet", "s_lgb")
sv = summarize(*V); del V
T = build("test85", "cache/v3k_test_85.parquet", "cache/v3k_test_scores.parquet", ["rn_xgbbin", "rn_xgb", "rn_lgb"],
          "cache/v1_test_scores.parquet", "s_lgb")
st = summarize(*T); del T

M = ["n", "rep", "gp30", "gp_any", "sas", "knn", "v1only", "v3konly", "nsrc", "logp", "knnrel", "ncand", "c_sas", "c_knn", "c_nsrc", "c_rep"]
out("Rata-rata per user (top-30 blend final). Kolom c_* = seluruh kandidat user.")
out(f"{'':22s} " + " ".join(f"{m:>7s}" for m in M))
for nm, s in [("VAL 78 semua", sv), ("TEST 85 semua", st)]:
    out(f"{nm:22s} " + " ".join(f"{s[m].mean():7.2f}" for m in M) + f"   users {s.height}")
out("\nPer segmen u_age (VAL / TEST); share user val vs test:")
for sg in sorted(sv["seg"].unique().to_list()):
    a, b = sv.filter(pl.col("seg") == sg), st.filter(pl.col("seg") == sg)
    out(f"{sg} share {a.height/sv.height:.3f}/{b.height/st.height:.3f}")
    out(f"{'  val':22s} " + " ".join(f"{a[m].mean():7.2f}" for m in M))
    out(f"{'  test':22s} " + " ".join(f"{b[m].mean():7.2f}" for m in M))
    flag = [m for m in ["rep", "gp30", "sas", "knn", "v1only", "nsrc", "ncand"] if a[m].mean() > 0 and abs(b[m].mean() / a[m].mean() - 1) > 0.25]
    if flag:
        out(f"  !! beda >25% di dalam segmen: {flag}")
out(f"\nUser test dengan top-30 < 30 item: {(st['n'] < 30).sum()} | val: {(sv['n'] < 30).sum()}")
log.close()
