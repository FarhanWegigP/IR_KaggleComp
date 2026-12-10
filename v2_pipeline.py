"""v2 pipeline (Fase 0): versi modular dari notebook v1 + cache + penanda sumber kandidat.

Logika kandidat/fitur SAMA dengan ecommerce_recsys_twostage.ipynb (v1), supaya angka bisa
direproduksi. Bedanya:
  - tiap kandidat diberi penanda sumber (src_ui, src_cv, src_c2b, src_gp, src_cat, src_br)
    -> dipakai untuk analisa error, BUKAN fitur (masuk EXCLUDE) supaya model = v1,
  - hasil build() di-cache ke cache/*.parquet,
  - validasi bisa di beberapa cut (default 71 dan 78).
"""
import gc
import os
import time
import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl
import lightgbm as lgb

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

DATA_DIR = Path("data")
CACHE = Path("cache"); CACHE.mkdir(exist_ok=True)
OUT_DIR = Path("output"); OUT_DIR.mkdir(exist_ok=True)

TOP_N = 30
SEED = 42
DAY0 = dt.date(2024, 10, 1)
TEST_CUT = 85
NEG_FRAC = 0.4

N_LAST_ITEMS = 10
N_COVIS = 100
N_C2B = 40
N_GLOBAL_POP = 150
N_CAT_POP = 30
N_BRAND_POP = 10

SRC_COLS = ["src_ui", "src_cv", "src_c2b", "src_gp", "src_cat", "src_br"]
EXCLUDE = {"user_id", "product_id", "y", "cut", *SRC_COLS}

# ---------------------------------------------------------------- data
_ev = None
_items = None


def load():
    global _ev, _items
    if _ev is None:
        _ev = (pl.read_parquet(str(DATA_DIR / "event_part*.parquet"))
                 .with_columns((pl.col("event_time") - pl.lit(DAY0)).dt.total_days().cast(pl.Int16).alias("day"))
                 .drop("event_time")
                 .with_columns(pl.col("user_id").cast(pl.Int32), pl.col("product_id").cast(pl.Int32)))
        it = (pl.read_csv(DATA_DIR / "item.csv")
                .with_columns(pl.col("product_id").cast(pl.Int32),
                              pl.concat_str([pl.col(c).fill_null("") for c in ["category1", "category2", "category3"]],
                                            separator=">").alias("cat")))
        _items = it.with_columns(
            pl.col("cat").cast(pl.Categorical).to_physical().cast(pl.Int32).alias("cat_id"),
            pl.col("category1").fill_null("").cast(pl.Categorical).to_physical().cast(pl.Int32).alias("cat1_id"),
            pl.col("brand").cast(pl.Categorical).to_physical().cast(pl.Int32).alias("brand_id"),
            pl.col("price").cast(pl.Float32))
    return _ev, _items


def item_f():
    return load()[1].select("product_id", "cat_id", "cat1_id", "brand_id", "price")


def sub_users():
    return pl.read_csv(DATA_DIR / "sample_submission.csv")["user_id"].cast(pl.Int32)


def week_target(cut, users=None):
    """Pasangan (user, item) DIBELI pada [cut, cut+7) oleh user yang punya riwayat sebelum cut."""
    ev, _ = load()
    t = (ev.filter((pl.col("day") >= cut) & (pl.col("day") < cut + 7) & (pl.col("buy") == 1))
           .select("user_id", "product_id").unique())
    hist_users = ev.filter(pl.col("day") < cut)["user_id"].unique()
    t = t.filter(pl.col("user_id").is_in(hist_users.implode()))
    if users is not None:
        t = t.filter(pl.col("user_id").is_in(users.implode()))
    return t


# ---------------------------------------------------------------- kandidat + fitur (= v1)
def _build(cut, users):
    ev, _ = load()
    ITEM_F = item_f()
    hist = ev.filter(pl.col("day") < cut)
    U = pl.DataFrame({"user_id": users.cast(pl.Int32)})
    uh = hist.join(U, on="user_id", how="semi")

    ui = uh.group_by("user_id", "product_id").agg(
        (cut - pl.col("day").max()).alias("ui_age"),
        (cut - pl.col("day").min()).alias("ui_first_age"),
        pl.len().alias("ui_n"),
        pl.col("cart").sum().alias("ui_cart"),
        pl.col("buy").sum().alias("ui_buy"),
        (cut - pl.col("day").filter(pl.col("cart") == 1).max()).alias("ui_cart_age"),
        (cut - pl.col("day").filter(pl.col("buy") == 1).max()).alias("ui_buy_age"),
        (pl.col("day") >= cut - 7).sum().alias("ui_n7"),
        (np.e ** (-(cut - pl.col("day")) / 7.0)).sum().cast(pl.Float32).alias("ui_decay"))
    ui = ui.with_columns(
        ((pl.col("ui_cart_age").is_not_null()) &
         (pl.col("ui_buy_age").is_null() | (pl.col("ui_cart_age") < pl.col("ui_buy_age")))).cast(pl.Int8).alias("ui_cart_pending"),
        pl.col("ui_age").rank("ordinal").over("user_id").alias("ui_recency_rank"))

    last = (uh.sort("day", descending=True).unique(["user_id", "product_id"], keep="first")
              .sort(["user_id", "day"], descending=[False, True])
              .group_by("user_id").head(N_LAST_ITEMS)
              .with_columns(pl.col("product_id").cum_count().over("user_id").alias("r")))

    x = hist.filter(pl.col("day") >= cut - 28).select("user_id", "day", "product_id")
    x = x.join(x.group_by("user_id", "day").len().filter(pl.col("len") <= 30), on=["user_id", "day"], how="semi")
    cv = (x.join(x, on=["user_id", "day"]).filter(pl.col("product_id") != pl.col("product_id_right"))
            .group_by("product_id", "product_id_right").agg(pl.len().alias("w"))
            .sort("w", descending=True).group_by("product_id").head(30))
    cc = (last.select("user_id", "product_id", "r").join(cv, on="product_id")
              .with_columns((pl.col("w") / pl.col("r")).alias("ww"))
              .group_by("user_id", "product_id_right")
              .agg(pl.col("ww").sum().cast(pl.Float32).alias("cv_score"), pl.len().alias("cv_n"))
              .rename({"product_id_right": "product_id"})
              .sort("cv_score", descending=True).group_by("user_id").head(N_COVIS))
    del x, cv; gc.collect()

    cl = hist.filter(pl.col("day") >= cut - 56).select("user_id", "day", "product_id")
    bb = hist.filter((pl.col("day") >= cut - 56) & (pl.col("buy") == 1)).select("user_id", "day", "product_id")
    c2b = (cl.join(bb, on="user_id")
             .filter((pl.col("day_right") - pl.col("day")).is_between(0, 3) &
                     (pl.col("product_id") != pl.col("product_id_right")))
             .group_by("product_id", "product_id_right").agg(pl.len().alias("w2"))
             .sort("w2", descending=True).group_by("product_id").head(20))
    cb = (last.select("user_id", "product_id", "r").join(c2b, on="product_id")
              .with_columns((pl.col("w2") / pl.col("r")).alias("ww"))
              .group_by("user_id", "product_id_right").agg(pl.col("ww").sum().cast(pl.Float32).alias("c2b_score"))
              .rename({"product_id_right": "product_id"})
              .sort("c2b_score", descending=True).group_by("user_id").head(N_C2B))
    del cl, bb, c2b; gc.collect()

    b = hist.filter(pl.col("buy") == 1)
    pop = hist.filter(pl.col("day") >= cut - 28).group_by("product_id").agg(
        (pl.col("buy") * (pl.col("day") >= cut - 7)).sum().alias("i_buy7"),
        (pl.col("buy") * (pl.col("day") >= cut - 14)).sum().alias("i_buy14"),
        pl.col("buy").sum().alias("i_buy28"),
        (pl.col("day") >= cut - 7).sum().alias("i_click7"),
        (pl.col("day") >= cut - 14).sum().alias("i_click14"),
        (pl.col("cart") * (pl.col("day") >= cut - 14)).sum().alias("i_cart14"),
        (pl.col("day") >= cut - 3).sum().alias("i_click3"))
    pop = pop.with_columns(
        (pl.col("i_buy7") / (pl.col("i_buy14") + 1)).cast(pl.Float32).alias("i_trend"),
        (pl.col("i_buy14") / (pl.col("i_click14") + 1)).cast(pl.Float32).alias("i_conv"),
        (pl.col("i_click3") / (pl.col("i_click14") + 1)).cast(pl.Float32).alias("i_click_trend"),
        pl.col("i_buy7").rank("ordinal", descending=True).alias("i_pop_rank"))
    gp = pop.sort("i_buy7", descending=True).head(N_GLOBAL_POP).select("product_id")

    lastf = last.join(ITEM_F, on="product_id")
    ucat = lastf.select("user_id", "cat_id").unique()
    cp = (b.filter(pl.col("day") >= cut - 14).join(ITEM_F, on="product_id")
            .group_by("cat_id", "product_id").len().sort("len", descending=True)
            .group_by("cat_id").head(N_CAT_POP).select("cat_id", "product_id"))
    ubr = lastf.select("user_id", "brand_id").drop_nulls().unique()
    bp = (b.filter(pl.col("day") >= cut - 28).join(ITEM_F, on="product_id").drop_nulls("brand_id")
            .group_by("brand_id", "product_id").len().sort("len", descending=True)
            .group_by("brand_id").head(N_BRAND_POP).select("brand_id", "product_id"))

    srcs = [
        ("src_ui", ui.select("user_id", "product_id")),
        ("src_cv", cc.select("user_id", "product_id")),
        ("src_c2b", cb.select("user_id", "product_id")),
        ("src_gp", U.join(gp, how="cross")),
        ("src_cat", ucat.join(cp, on="cat_id").select("user_id", "product_id")),
        ("src_br", ubr.join(bp, on="brand_id").select("user_id", "product_id")),
    ]
    cand = (pl.concat([d.unique().with_columns(pl.lit(s).alias("src")) for s, d in srcs])
              .with_columns(pl.lit(1, pl.Int8).alias("one"))
              .pivot(on="src", index=["user_id", "product_id"], values="one", aggregate_function="max"))
    for s in SRC_COLS:
        cand = cand.with_columns(pl.col(s).fill_null(0).cast(pl.Int8)) if s in cand.columns else \
               cand.with_columns(pl.lit(0, pl.Int8).alias(s))

    uf = uh.join(ITEM_F, on="product_id", how="left").group_by("user_id").agg(
        pl.len().alias("u_n"), pl.col("buy").sum().alias("u_buy"), pl.col("cart").sum().alias("u_cart"),
        (cut - pl.col("day").max()).alias("u_age"), (cut - pl.col("day").min()).alias("u_tenure"),
        pl.col("product_id").n_unique().alias("u_items"), (pl.col("day") >= cut - 7).sum().alias("u_n7"),
        pl.col("day").n_unique().alias("u_days"), pl.col("price").mean().cast(pl.Float32).alias("u_price"))
    ucf = (uh.join(ITEM_F, on="product_id").group_by("user_id", "cat_id")
             .agg(pl.len().alias("uc_n"), (cut - pl.col("day").max()).alias("uc_age")))
    ubf = (uh.join(ITEM_F, on="product_id").drop_nulls("brand_id").group_by("user_id", "brand_id")
             .agg(pl.len().alias("ub_n"), (cut - pl.col("day").max()).alias("ub_age")))

    f = (cand.join(ui, on=["user_id", "product_id"], how="left")
             .join(cc, on=["user_id", "product_id"], how="left")
             .join(cb, on=["user_id", "product_id"], how="left")
             .join(pop, on="product_id", how="left")
             .join(ITEM_F, on="product_id", how="left")
             .join(uf, on="user_id", how="left")
             .join(ucf, on=["user_id", "cat_id"], how="left")
             .join(ubf, on=["user_id", "brand_id"], how="left"))
    f = f.with_columns(
        (pl.col("uc_n") / pl.col("u_n")).cast(pl.Float32).alias("uc_frac"),
        (pl.col("ub_n") / pl.col("u_n")).cast(pl.Float32).alias("ub_frac"),
        (pl.col("price") / pl.col("u_price")).cast(pl.Float32).alias("price_ratio"),
        pl.col("ui_n").is_not_null().cast(pl.Int8).alias("is_repeat"),
        pl.col("cv_score").rank("ordinal", descending=True).over("user_id").alias("cv_rank"),
        pl.col("c2b_score").rank("ordinal", descending=True).over("user_id").alias("c2b_rank"))
    return f


def build(cut, users, tag):
    """build() dengan cache. `tag` membedakan himpunan user (mis. 'tgt' = pembeli minggu target, 'test')."""
    p = CACHE / f"v2base_{tag}_{cut}.parquet"
    if p.exists():
        return pl.read_parquet(p)
    t = time.time()
    f = _build(cut, users)
    f.write_parquet(p)
    print(f"  build cut={cut} tag={tag}: {f.height:,} baris ({time.time()-t:.0f}s)")
    return f


def add_label(cut, f):
    t = week_target(cut).with_columns(pl.lit(1, pl.Int8).alias("y"))
    return f.join(t, on=["user_id", "product_id"], how="left").with_columns(pl.col("y").fill_null(0))


def train_frame(cuts):
    parts = []
    for c in cuts:
        users = week_target(c)["user_id"].unique()
        f = add_label(c, build(c, users, "tgt"))
        f = f.filter(pl.col("y").max().over("user_id") == 1)
        f = f.filter((pl.col("y") == 1) | (pl.int_range(pl.len()).shuffle(seed=SEED + c) < pl.len() * NEG_FRAC))
        parts.append(f.with_columns(pl.lit(c, pl.Int16).alias("cut")))
        gc.collect()
    return pl.concat(parts, how="diagonal_relaxed").sort(["cut", "user_id"])


# ---------------------------------------------------------------- model
def fit_lgb(tr, feats):
    grp = tr.group_by(["cut", "user_id"], maintain_order=True).len()["len"].to_numpy()
    m = lgb.LGBMRanker(
        objective="lambdarank", lambdarank_truncation_level=TOP_N, n_estimators=600, learning_rate=0.04,
        num_leaves=63, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
        reg_lambda=1.0, random_state=SEED, verbose=-1)
    m.fit(tr.select(feats).to_pandas(), tr["y"].to_numpy(), group=grp)
    return m


def fit_xgb(tr, feats):
    qid = tr.select((pl.col("cut").cast(pl.Int64) * 10_000_000 + pl.col("user_id")).alias("q"))["q"].to_numpy()
    m = xgb.XGBRanker(
        objective="rank:ndcg", lambdarank_num_pair_per_sample=8, n_estimators=700, learning_rate=0.05,
        max_depth=8, min_child_weight=20, subsample=0.8, colsample_bytree=0.7, tree_method="hist",
        device="cuda", random_state=SEED)
    m.fit(tr.select(feats).to_numpy(), tr["y"].to_numpy(), qid=qid)
    return m


def predict(model, df, feats):
    X = df.select(feats).to_pandas() if isinstance(model, lgb.LGBMRanker) else df.select(feats).to_numpy()
    return model.predict(X)


def recall_at_k(df, score_col, truth, k=TOP_N):
    top = df.select("user_id", "product_id", score_col).sort(score_col, descending=True).group_by("user_id").head(k)
    return truth.join(top, on=["user_id", "product_id"], how="semi").height / truth.height


def add_rank(df, score_col, name="pred_rank"):
    return df.with_columns(pl.col(score_col).rank("ordinal", descending=True).over("user_id").alias(name))
