"""ID kategori/brand yang STABIL (deterministik dari item.csv), pengganti kolom cat_id/cat1_id/brand_id di cache.

Kode di cache berasal dari pl.Categorical.to_physical() yang urutannya tergantung proses build, sehingga
tidak konsisten antar file cache (lihat bb_v4_checks.py §1, EXPERIMENTS.md §15).
Kode di sini: urutan alfabet string, 0 = null/tak dikenal (dipakai DCN), atau null (dipakai GBDT, mode='gbdt').
"""
import polars as pl
import v2_pipeline as P

CAT_COLS = ["cat_id", "cat1_id", "brand_id"]
_IDS = None


def stable_ids():
    global _IDS
    if _IDS is None:
        it = (pl.read_csv(P.DATA_DIR / "item.csv")
                .with_columns(pl.col("product_id").cast(pl.Int32),
                              pl.concat_str([pl.col(c).fill_null("") for c in ["category1", "category2", "category3"]],
                                            separator=">").alias("cat"),
                              pl.col("category1").fill_null("").alias("cat1")))
        out = it.select("product_id")
        for src, dst in [("cat", "cat_id"), ("cat1", "cat1_id"), ("brand", "brand_id")]:
            vals = sorted(it[src].drop_nulls().unique().to_list())
            mp = {v: i + 2 for i, v in enumerate(vals)}           # 0 = null/tak dikenal, 1 = cadangan
            out = out.with_columns(it[src].replace_strict(mp, default=0, return_dtype=pl.Int32).fill_null(0).alias(dst))
        _IDS = out
    return _IDS


def cards():
    ids = stable_ids()
    return {c: int(ids[c].max()) + 1 for c in CAT_COLS}


def fix_ids(df, mode="dcn"):
    """Ganti kolom ID di df dengan versi stabil. mode='gbdt': brand tak dikenal -> null (seperti cache asli)."""
    out = df.drop([c for c in CAT_COLS if c in df.columns]).join(stable_ids(), on="product_id", how="left")
    if mode == "gbdt":
        return out.with_columns(pl.when(pl.col("brand_id") == 0).then(None).otherwise(pl.col("brand_id")).alias("brand_id"),
                                pl.col("cat_id").fill_null(0), pl.col("cat1_id").fill_null(0))
    return out.with_columns([pl.col(c).fill_null(0) for c in CAT_COLS])
