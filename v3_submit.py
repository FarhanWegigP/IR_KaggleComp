"""Submission v3: latih di TRAIN_CUTS[85], prediksi minggu 25-31 Des untuk user sample_submission.

python v3_submit.py --models lgb,xgb [--sas] [--neg 0.15] [--tag v3] [--seeds 1] [--out submission_v3.csv]
"""
import argparse
import gc
import time
import numpy as np
import polars as pl
import v2_pipeline as P
import v3_build as B
import v3_run as R

ap = argparse.ArgumentParser()
ap.add_argument("--models", default="lgb,xgb")
ap.add_argument("--neg", type=float, default=0.15)
ap.add_argument("--tag", default="v3")
ap.add_argument("--sas", action="store_true")
ap.add_argument("--knn", action="store_true")
ap.add_argument("--seeds", type=int, default=1)
ap.add_argument("--out", default="submission_v3.csv")
a = ap.parse_args()

T = time.time()
ext = None
if a.sas or a.knn:
    import v3_sasrec
    ext = v3_sasrec.SasSource()
if a.knn:
    import v3_knn
    ext = v3_knn.MultiExt(ext, v3_knn.KnnSource(ext))
cut = P.TEST_CUT
tr = pl.concat([B.train_part(c, a.neg, a.tag, ext) for c in R.TRAIN_CUTS[cut]], how="diagonal_relaxed").sort(["cut", "user_id"])
users = P.sub_users()
te = B.eval_frame(cut, users, a.tag, ext, name="test")
feats = R.feat_cols(tr)
if ext is not None:
    ext.release()
print(f"train {tr.height:,} | test {te.height:,} ({te.height/users.len():.0f}/user) | {len(feats)} fitur", flush=True)

models = a.models.split(",")
for mname in models:
    preds = []
    for s in range(a.seeds):
        seed = P.SEED + s
        if mname == "lgb":
            m = R.fit_lgb(tr, feats, seed=seed)
        elif mname == "lgbbin":
            m = R.fit_lgb(tr, feats, obj="binary", seed=seed)
        elif mname == "xgb":
            m = R.fit_xgb(tr, feats, seed=seed)
        elif mname == "xgbbin":
            m = R.fit_xgb(tr, feats, obj="binary", seed=seed)
        p = R.predict(m, te, feats)
        te = te.with_columns(pl.Series("_p", p))
        preds.append(te.select((pl.col("_p").rank("average").over("user_id") / pl.len().over("user_id")))[:, 0].to_numpy())
        del m; gc.collect()
        print(f"  {mname} seed {seed} selesai ({time.time()-T:.0f}s)", flush=True)
    te = te.with_columns(pl.Series(f"rn_{mname}", np.mean(preds, axis=0)))
te = te.with_columns(pl.mean_horizontal([pl.col(f"rn_{m}") for m in models]).alias("score"))
te.select("user_id", "product_id", "score", *[f"rn_{m}" for m in models]).write_parquet(P.CACHE / f"{a.tag}_test_scores.parquet")

top = te.select("user_id", "product_id", "score").sort("score", descending=True).group_by("user_id").head(P.TOP_N)
ev, _ = P.load()
fill = (ev.filter((pl.col("day") >= cut - 7) & (pl.col("buy") == 1)).group_by("product_id").len()
          .sort("len", descending=True).head(P.TOP_N * 2)["product_id"].to_list())
lists = dict(top.sort(["user_id", "score"], descending=[False, True])
               .group_by("user_id", maintain_order=True).agg(pl.col("product_id")).iter_rows())
rows = []
for u in users.to_list():
    rec = list(dict.fromkeys(lists.get(u, [])))
    for p in fill:
        if len(rec) >= P.TOP_N:
            break
        if p not in rec:
            rec.append(p)
    rows.append((u, ",".join(map(str, rec[:P.TOP_N]))))
out = pl.DataFrame(rows, schema=["user_id", "item_ids"], orient="row")
assert out.height == users.len() and out["user_id"].n_unique() == users.len()
lens = out["item_ids"].str.split(",").list.len()
assert lens.max() <= P.TOP_N and lens.min() == P.TOP_N
out.write_csv(P.OUT_DIR / a.out)
print(f"Tersimpan output/{a.out} | {time.time()-T:.0f}s")
