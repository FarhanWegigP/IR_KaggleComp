"""v4: harness eksperimen di atas frame v3b + SASRec (tanpa kNN).

Komponen:
  - frames(tag, cut)       : train parts (TRAIN_CUTS[cut]) + eval frame (val: pembeli minggu target; 85: user test)
  - blok fitur tambahan     : fungsi (cut, keys) -> DataFrame(user_id, product_id, fitur...), di-cache per (blok, kind, cut)
  - fit/predict             : lgbnn, lgb, lgbbin, xgb, xgbbin, cat (CatBoost YetiRank GPU)
  - recall + simpan prediksi: cache/v4p_{exp}_{cut}.parquet (user_id, product_id, s)
  - submission              : output/subs/{exp}.csv (30 ID unik, sisa diisi pop 7 hari)
Semua hasil di-append ke output/v4_results.tsv.
"""
import gc
import time
from pathlib import Path

import numpy as np
import polars as pl

import v2_pipeline as P
import v3_build as B
import v3_run as R

SUBS = P.OUT_DIR / "subs"; SUBS.mkdir(exist_ok=True)
RES = P.OUT_DIR / "v4_results.tsv"
VAL_CUTS = [71, 78]
TRAIN_CUTS = dict(R.TRAIN_CUTS)       # 71<-[57,60,64], 78<-[64,67,71], 85<-[71,74,78]
NEG = 0.15

_EXT = {}


def ext(kind="sas"):
    if kind is None:
        return None
    if kind not in _EXT:
        import v3_sasrec
        _EXT[kind] = v3_sasrec.SasSource()
    return _EXT[kind]


def release():
    for e in _EXT.values():
        e.release()


def train_frame(tag, cuts, neg=NEG, ext_kind="sas"):
    return pl.concat([B.train_part(c, neg, tag, ext(ext_kind)) for c in cuts], how="diagonal_relaxed").sort(["cut", "user_id"])


def eval_frame(tag, cut, ext_kind="sas"):
    if cut == P.TEST_CUT:
        return B.eval_frame(cut, P.sub_users(), tag, ext(ext_kind), name="test")
    return B.eval_frame(cut, P.week_target(cut)["user_id"].unique(), tag, ext(ext_kind))


# ------------------------------------------------------------------ blok fitur
BLOCKS = {}


def block(name):
    def deco(fn):
        BLOCKS[name] = fn
        return fn
    return deco


def add_blocks(df, names, kind, cut):
    """Join blok fitur ke df (per cut). kind: 'tr' / 'tgt' / 'test' (kunci cache)."""
    for nm in names:
        p = P.CACHE / f"blk_{nm}_{kind}_{cut}.parquet"
        if p.exists():
            b = pl.read_parquet(p)
        else:
            t = time.time()
            b = BLOCKS[nm](cut, df.select("user_id", "product_id"))
            b.write_parquet(p)
            print(f"    blok {nm} {kind} {cut}: {b.width-2} kolom ({time.time()-t:.0f}s)", flush=True)
        df = df.join(b, on=["user_id", "product_id"], how="left")
        del b; gc.collect()
    return df


def add_blocks_train(tr, names):
    if not names:
        return tr
    return pl.concat([add_blocks(tr.filter(pl.col("cut") == c), names, "tr", c)
                      for c in tr["cut"].unique().sort().to_list()], how="diagonal_relaxed")


# ------------------------------------------------------------------ model
def fit(mname, tr, feats, seed=P.SEED, **kw):
    if mname == "lgbnn":
        return R.fit_lgb(tr, feats, norm=False, seed=seed, **kw)
    if mname == "lgb":
        return R.fit_lgb(tr, feats, seed=seed, **kw)
    if mname == "lgbbin":
        return R.fit_lgb(tr, feats, obj="binary", seed=seed, **kw)
    if mname == "xgb":
        return R.fit_xgb(tr, feats, seed=seed, **kw)
    if mname == "xgbbin":
        return R.fit_xgb(tr, feats, obj="binary", seed=seed, **kw)
    if mname == "cat":
        return fit_cat(tr, feats, seed=seed, **kw)
    if mname == "xgbpair":
        return R.fit_xgb(tr, feats, obj="rank:pairwise", seed=seed, **kw)
    if mname.startswith("nn"):          # nnpair / nnlist / nnbce / nnmix
        import v5_nn
        return v5_nn.fit_nn(tr, feats, loss=mname[2:], seed=seed, **kw)
    raise ValueError(mname)


def fit_cat(tr, feats, seed=P.SEED, iters=3000, loss="YetiRank"):
    from catboost import CatBoostRanker, Pool
    X = tr.select(feats).to_numpy().astype(np.float32)
    gid = tr.select((pl.col("cut").cast(pl.Int64) * 10_000_000 + pl.col("user_id")).alias("q"))["q"].to_numpy()
    m = CatBoostRanker(loss_function=loss, iterations=iters, learning_rate=0.06, depth=8, task_type="GPU",
                       random_seed=seed, verbose=0, border_count=254)
    m.fit(Pool(X, tr["y"].to_numpy(), group_id=gid))
    return m


def predict(m, df, feats):
    return R.predict(m, df, feats)


def feat_cols(df, drop=()):
    return [c for c in R.feat_cols(df) if not any(c.startswith(d) for d in drop) and not c.startswith("knn_")]


def recall(va, s, tv):
    top = (va.select("user_id", "product_id", "is_repeat", pl.Series("s", s))
             .sort(["s", "product_id"], descending=[True, False]).group_by("user_id", maintain_order=True).head(P.TOP_N))
    h = tv.join(top, on=["user_id", "product_id"], how="inner")
    n = tv.height
    return h.height / n, (h["is_repeat"] == 1).sum() / n, (h["is_repeat"] == 0).sum() / n


def save_pred(exp, cut, df, s):
    df.select("user_id", "product_id").with_columns(pl.Series("s", s, dtype=pl.Float32)).write_parquet(P.CACHE / f"v4p_{exp}_{cut}.parquet")


def log_result(exp, res, note=""):
    new = not RES.exists()
    with open(RES, "a", encoding="utf-8") as f:
        if new:
            f.write("time\texp\tcut71\tcut78\tavg\texp71\texp78\tnote\n")
        r71, r78 = res.get(71, (np.nan,) * 3), res.get(78, (np.nan,) * 3)
        avg = np.nanmean([r71[0], r78[0]])
        f.write(f"{time.strftime('%m-%d %H:%M')}\t{exp}\t{r71[0]:.4f}\t{r78[0]:.4f}\t{avg:.4f}\t{r71[2]:.4f}\t{r78[2]:.4f}\t{note}\n")
    return avg


# ------------------------------------------------------------------ submission
_FILL = None


def write_sub(scores, out_name):
    """scores: DataFrame(user_id, product_id, s) untuk user test. Tulis output/subs/{out_name}.csv."""
    global _FILL
    users = P.sub_users()
    if _FILL is None:
        ev, _ = P.load()
        _FILL = (ev.filter((pl.col("day") >= P.TEST_CUT - 7) & (pl.col("buy") == 1)).group_by("product_id").len()
                   .sort(["len", "product_id"], descending=[True, False]).head(P.TOP_N * 2)["product_id"].to_list())
    top = (scores.sort(["s", "product_id"], descending=[True, False])
                 .group_by("user_id", maintain_order=True).head(P.TOP_N))
    lists = dict(top.group_by("user_id", maintain_order=True).agg(pl.col("product_id")).iter_rows())
    rows = []
    for u in users.to_list():
        rec = list(dict.fromkeys(lists.get(u, [])))
        for p in _FILL:
            if len(rec) >= P.TOP_N:
                break
            if p not in rec:
                rec.append(p)
        rows.append((u, ",".join(map(str, rec[:P.TOP_N]))))
    out = pl.DataFrame(rows, schema=["user_id", "item_ids"], orient="row")
    lens = out["item_ids"].str.split(",").list
    assert out.height == users.len() and out["user_id"].n_unique() == users.len()
    assert (lens.len() == P.TOP_N).all() and (lens.unique().list.len() == P.TOP_N).all()
    path = SUBS / f"{out_name}.csv"
    out.write_csv(path)
    return path


def rrf(specs, k=20, cut=None, users=None):
    """specs: list of (path_or_df, col, w). Skor = sum w/(k+rank). Kembalikan DataFrame(user_id, product_id, s)."""
    d = None
    for i, (src, col, w) in enumerate(specs):
        x = pl.read_parquet(src, columns=["user_id", "product_id", col]) if isinstance(src, (str, Path)) else src.select("user_id", "product_id", col)
        x = (x.with_columns(pl.col(col).rank("ordinal", descending=True).over("user_id").alias("_r"))
               .filter(pl.col("_r") <= 300)
               .select("user_id", "product_id", (w / (k + pl.col("_r").cast(pl.Float64))).alias(f"z{i}")))
        d = x if d is None else d.join(x, on=["user_id", "product_id"], how="full", coalesce=True)
    zc = [c for c in d.columns if c.startswith("z")]
    return d.select("user_id", "product_id", pl.sum_horizontal([pl.col(c).fill_null(0) for c in zc]).alias("s"))
