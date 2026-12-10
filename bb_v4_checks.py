"""Cek pendukung v4 DCN (10 Des 2026). Laporan: output/bb_v4_checks.txt

1. Konsistensi cat_id/brand_id antar file cache (kode fisik pl.Categorical berbeda antar proses build).
2. Verifikasi recall DCN dengan R.recall_report (fungsi lama) + tie-break acak (cut 71).
3. Skew komposisi top-30 DCN: test 85 vs val 78 per segmen u_age.
python bb_v4_checks.py
"""
import numpy as np
import polars as pl
import v2_pipeline as P
import v3_run as R

print("== 1. konsistensi kode kategori vs v3k_train_57 (pecahan produk dengan kode berbeda)")
cols = ["product_id", "cat_id", "brand_id"]
fs = [f"v3k_train_{c}_0.15" for c in [57, 60, 64, 67, 71, 74, 78]] + ["v3k_tgt_71", "v3k_tgt_78", "v3k_test_85"]
ref = pl.read_parquet(P.CACHE / f"{fs[0]}.parquet", columns=cols).unique("product_id")
for f in fs:
    j = ref.join(pl.read_parquet(P.CACHE / f"{f}.parquet", columns=cols).unique("product_id"), on="product_id", suffix="_o")
    print(f"  {f:22s} cat beda {(j['cat_id'] != j['cat_id_o']).mean():.2f}  brand beda {(j['brand_id'] != j['brand_id_o']).mean():.2f}")

print("== 2. verifikasi recall DCN cut 71 (v4h_noid3) vs GBDT v3k")
tv = P.week_target(71); P._ev = None
rep = pl.read_parquet(P.CACHE / "v3k_tgt_71.parquet", columns=["user_id", "product_id", "is_repeat"])
d = pl.read_parquet(P.CACHE / "v4h_noid3_pred_71.parquet").join(rep, on=["user_id", "product_id"])
g = pl.read_parquet(P.CACHE / "v3k_pred_71.parquet").join(rep, on=["user_id", "product_id"])
print("  dcn     ", R.recall_report(d, "s_dcn", tv))
for c in ["s_xgbbin", "s_xgb", "s_lgb"]:
    print(f"  {c:8s}", R.recall_report(g, c, tv))
print("  tie dalam user:", d.height - d.select("user_id", "s_dcn").unique().height)
rng = np.random.default_rng(1)
d2 = d.with_columns((pl.col("s_dcn") + pl.Series(rng.normal(0, 1e-6, d.height))).alias("z"))
print("  tie-break acak:", R.recall_report(d2, "z", tv)[0])
t1 = d.sort("s_dcn", descending=True).group_by("user_id").head(30).select("user_id", "product_id")
t2 = g.sort("s_xgbbin", descending=True).group_by("user_id").head(30).select("user_id", "product_id")
print("  overlap top30 dcn vs xgbbin:", round(t1.join(t2, on=["user_id", "product_id"]).height / t1.height, 3))
del d, g, d2, rep


def comp(path, col, frame):
    x = pl.read_parquet(path, columns=["user_id", "product_id", col])
    t = x.sort(["user_id", col, "product_id"], descending=[False, True, False]).group_by("user_id", maintain_order=True).head(30)
    f = pl.read_parquet(frame, columns=["user_id", "product_id", "is_repeat", "u_age", "gp_r", "sas_r", "nsrc"])
    t = t.join(f, on=["user_id", "product_id"], how="left")
    seg = pl.when(pl.col("u_age") <= 3).then(pl.lit("0-3")).when(pl.col("u_age") <= 14).then(pl.lit("4-14")).otherwise(pl.lit("15+"))
    nu = pl.col("user_id").n_unique()
    return (t.with_columns(seg.alias("seg")).group_by("seg")
             .agg((pl.col("is_repeat").sum() / nu).alias("slot_repeat"), ((pl.col("gp_r") <= 30).sum() / nu).alias("slot_gp30"),
                  (pl.col("sas_r").is_not_null().sum() / nu).alias("slot_sas"), pl.col("nsrc").mean().alias("nsrc")).sort("seg"))


print("== 3. skew top-30 DCN: val 78 vs test 85")
print(comp(P.CACHE / "v4h_noid3_pred_78.parquet", "s_dcn", P.CACHE / "v3k_tgt_78.parquet"))
print(comp(P.CACHE / "v4dcn_test_scores.parquet", "s_dcn", P.CACHE / "v3k_test_85.parquet"))
