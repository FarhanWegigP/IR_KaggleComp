"""E4: model khusus explore (ide TREx, Li dkk. SIGIR 2024, DOI: 10.1145/3626772.3657835).

Model utama (xgbbin, semua kandidat) + model explore (xgbbin, hanya kandidat is_repeat==0).
Varian skor akhir (keduanya probabilitas biner dengan downsampling negatif yang sama -> skala sebanding):
  rep  : kandidat repeat = p_main
  e4r  : explore = p_exp                      (ganti)
  e4m  : explore = (p_main + p_exp) / 2       (rata-rata)
  e4g  : explore = sqrt(p_main * p_exp)       (rata-rata geometrik)
python v4_explore.py [--cuts 71,78] [--sub]
"""
import argparse
import gc
import time

import numpy as np
import polars as pl

import v2_pipeline as P
import v4_lib as L

ap = argparse.ArgumentParser()
ap.add_argument("--cuts", default="71,78")
ap.add_argument("--sub", action="store_true")
ap.add_argument("--base", default="e1_xgbbin", help="prediksi model utama yang sudah ada (cache/v4p_{base}_{cut})")
a = ap.parse_args()
cuts = [int(c) for c in a.cuts.split(",")] + ([P.TEST_CUT] if a.sub else [])
res = {}
for cut in cuts:
    t = time.time()
    tr = L.train_frame("v4", L.TRAIN_CUTS[cut], ext_kind=None)
    va = L.eval_frame("v4", cut, ext_kind=None)
    feats = L.feat_cols(tr)
    tre = tr.filter(pl.col("is_repeat") == 0)
    m = L.fit("xgbbin", tre, feats)
    rep = va["is_repeat"].to_numpy() == 1
    pe = L.predict(m, va, feats)
    del m, tr, tre; gc.collect()
    pm = (pl.read_parquet(P.CACHE / f"v4p_{a.base}_{cut}.parquet")
            .join(va.select("user_id", "product_id").with_row_index("r"), on=["user_id", "product_id"])
            .sort("r")["s"].to_numpy())
    assert len(pm) == va.height
    var = {"e4r": np.where(rep, pm, pe), "e4m": np.where(rep, pm, (pm + pe) / 2),
           "e4g": np.where(rep, pm, np.sqrt(np.clip(pm, 0, 1) * np.clip(pe, 0, 1)))}
    tv = P.week_target(cut) if cut != P.TEST_CUT else None
    for k, s in var.items():
        L.save_pred(k, cut, va, s.astype(np.float32))
        if tv is not None:
            r = L.recall(va, s, tv)
            res.setdefault(k, {})[cut] = r
            print(f"  {k} cut {cut}: recall {r[0]:.4f} (rep {r[1]:.4f} exp {r[2]:.4f})", flush=True)
        else:
            print(f"  {k} test: {L.write_sub(va.select('user_id', 'product_id').with_columns(pl.Series('s', s)), k)}", flush=True)
    if tv is not None:
        r = L.recall(va, pm, tv)
        print(f"  base cut {cut}: recall {r[0]:.4f} (rep {r[1]:.4f} exp {r[2]:.4f}) [{time.time()-t:.0f}s]", flush=True)
    del va; gc.collect()
for k, r in res.items():
    print(f"  {k}: rata2 {L.log_result(k, r, 'model explore terpisah'):.4f}")
