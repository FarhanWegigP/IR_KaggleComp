"""lgbnn (LightGBM lambdarank_norm=False) dengan pilihan perlakuan ID kategori, hemat RAM (frame besar dibaca per batch).

--ids cache  : kolom cat_id/cat1_id/brand_id dari cache apa adanya (tidak konsisten antar proses build; = lgbnn lama)
--ids stable : dipetakan ulang dari item.csv (v4_ids.py), konsisten di semua cut
--ids none   : tanpa fitur ID
Validasi : python v4_lgbnn.py --ids stable [--cuts 71,78]      -> cache/v4lgb_{ids}_pred_{cut}.parquet (s_lgbnn)
Test     : python v4_lgbnn.py --ids stable --test              -> cache/v4lgb_{ids}_test_scores.parquet (s_lgbnn)
"""
import argparse
import gc
import time
import numpy as np
import polars as pl
import pyarrow.parquet as pq
import v2_pipeline as P
import v3_run as R
import v3_exp as E
import v4_ids

ap = argparse.ArgumentParser()
ap.add_argument("--ids", default="stable", choices=["cache", "stable", "none"])
ap.add_argument("--cuts", default="71,78")
ap.add_argument("--test", action="store_true")
ap.add_argument("--src", default="v3k", help="tag cache fitur (v3k, v5c)")
ap.add_argument("--drop", default="", help="prefix fitur yang dibuang, pisah koma (mis. cx_)")
ap.add_argument("--tag", default="")
a = ap.parse_args()
T = time.time()
TAG = a.tag or f"v4lgb_{a.ids}"
DROP = [d for d in a.drop.split(",") if d]


def prep(df):
    """ID stabil, urutan kolom dipertahankan (urutan fitur memengaruhi colsample LightGBM)."""
    if a.ids != "stable":
        return df
    cols = df.columns + [c for c in v4_ids.CAT_COLS if c not in df.columns]
    return v4_ids.fix_ids(df, mode="gbdt").select(cols)


def fit(cut):
    tr = prep(E.load_train(R.TRAIN_CUTS[cut], tag=a.src)).sort(["cut", "user_id"])
    feats = R.feat_cols(tr)
    if a.ids == "none":
        feats = [f for f in feats if f not in v4_ids.CAT_COLS]
    feats = [f for f in feats if not any(f.startswith(d) for d in DROP)]
    print(f"[{time.time()-T:.0f}s] cut {cut}: train {R.TRAIN_CUTS[cut]} {tr.height:,} baris | {len(feats)} fitur | ids={a.ids} src={a.src} drop={DROP}", flush=True)
    m = R.fit_lgb(tr, feats, norm=False)
    del tr; gc.collect()
    return m, feats


def score(m, feats, path):
    outs = []
    for b in pq.ParquetFile(path).iter_batches(batch_size=1_000_000):
        cols = ["user_id", "product_id", "is_repeat"] + [f for f in feats if f not in v4_ids.CAT_COLS] \
            + ([c for c in v4_ids.CAT_COLS if c in feats] if a.ids == "cache" else [])
        df = prep(pl.from_arrow(b).select(list(dict.fromkeys(cols))))
        s = m.predict(df.select(feats).to_numpy().astype(np.float32))
        outs.append(df.select("user_id", "product_id", "is_repeat").with_columns(pl.Series("s_lgbnn", s.astype(np.float32))))
        del df, b
    return pl.concat(outs)


if a.test:
    m, feats = fit(P.TEST_CUT)
    out = score(m, feats, P.CACHE / f"{a.src}_test_85.parquet")
    assert out["user_id"].n_unique() == P.sub_users().len()
    out.drop("is_repeat").write_parquet(P.CACHE / f"{TAG}_test_scores.parquet")
    print(f"[{time.time()-T:.0f}s] tersimpan cache/{TAG}_test_scores.parquet ({out.height:,} baris)")
else:
    res = {}
    for vc in [int(c) for c in a.cuts.split(",")]:
        m, feats = fit(vc)
        va = score(m, feats, P.CACHE / f"{a.src}_tgt_{vc}.parquet")
        tv = P.week_target(vc); P._ev = None
        r = R.recall_report(va, "s_lgbnn", tv)
        res[vc] = r[0]
        va.drop("is_repeat").write_parquet(P.CACHE / f"{TAG}_pred_{vc}.parquet")
        print(f"[{time.time()-T:.0f}s] cut {vc} {TAG}: recall@30 {r[0]:.4f} (rep {r[1]:.4f} exp {r[2]:.4f})", flush=True)
        del m, va; gc.collect()
    print(f"RINGKASAN {TAG}: " + " | ".join(f"{c}: {v:.4f}" for c, v in res.items()) + f" | rata {np.mean(list(res.values())):.4f}")
