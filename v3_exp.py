"""Eksperimen cepat di atas cache v3 (train parts + val frame), XGB GPU.

python v3_exp.py base binary weekly noid ...
"""
import sys
import time
import gc
import numpy as np
import polars as pl
import v2_pipeline as P
import v3_run as R

TAG = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].startswith("v3") else "v3"
NEG = 0.15
ID_COLS = ["cat_id", "cat1_id", "brand_id"]
WEEKLY = {71: [50, 57, 64], 78: [57, 64, 71]}


def load_train(cuts, tag=TAG, neg=NEG):
    return pl.concat([pl.read_parquet(P.CACHE / f"{tag}_train_{c}_{neg}.parquet") for c in cuts],
                     how="diagonal_relaxed").sort(["cut", "user_id"])


def run_variant(name, vc, va, tv):
    cuts = WEEKLY[vc] if "weekly" in name else (R.TRAIN_CUTS_V3[vc] if TAG == "v3" else R.TRAIN_CUTS[vc])
    tr = load_train(cuts)
    feats = R.feat_cols(tr)
    if "noid" in name:
        feats = [f for f in feats if f not in ID_COLS]
    if "nosas" in name:
        feats = [f for f in feats if not f.startswith("sas_")]
    if "noknn" in name:
        feats = [f for f in feats if not f.startswith("knn_")]
    if "nosrcs" in name:   # tanpa skor/rank sumber (cek kontribusinya)
        feats = [f for f in feats if not (f.endswith("_s") or f.endswith("_r"))]
    if name.startswith("lgbnn"):          # H1: lambdarank tanpa normalisasi per user
        m = R.fit_lgb(tr, feats, norm=False)
    elif name.startswith("lgbbin"):
        m = R.fit_lgb(tr, feats, obj="binary")
    elif name.startswith("lgb"):
        m = R.fit_lgb(tr, feats)
    else:
        obj = "binary" if "binary" in name else ("rank:pairwise" if "pair" in name else "rank:ndcg")
        m = R.fit_xgb(tr, feats, obj=obj)
    s = R.predict(m, va, feats)
    va2 = va.select("user_id", "product_id", "is_repeat").with_columns(pl.Series("s", s))
    va2.select("user_id", "product_id", pl.col("s").alias(f"s_{name}")).write_parquet(P.CACHE / f"{TAG}_exp_{name}_{vc}.parquet")
    r, rr, re = R.recall_report(va2, "s", tv)
    del m, tr; gc.collect()
    return r, rr, re


if __name__ == "__main__":
    variants = [v for v in sys.argv[1:] if not v.startswith("v3")] or ["base"]
    res = {}
    for vc in [71, 78]:
        tv = P.week_target(vc)
        va = pl.read_parquet(P.CACHE / f"{TAG}_tgt_{vc}.parquet")
        for v in variants:
            t = time.time()
            r, rr, re = run_variant(v, vc, va, tv)
            res[(v, vc)] = r
            print(f"cut {vc} {v:20s} recall {r:.4f} (rep {rr:.4f} exp {re:.4f}) [{time.time()-t:.0f}s]", flush=True)
        del va; gc.collect()
    print("\nrata-rata:")
    for v in variants:
        print(f"  {v:20s} {np.mean([res[(v, c)] for c in [71, 78]]):.4f}")
