"""v8 C: skor model lain (EASE, SASRec, NWB) untuk kandidat v8 -> cache/v8x_{cut}.parquet

Model-model ini dilatih per cut hanya dari hari < cut (EASE: closed form; SAS: cache/sas_{cut}.pt;
NWB: cache/v6_h11_{cut}.pt), jadi aman dari kebocoran.
python v8_extra.py 57,60,64,67,71,74,78,85
"""
import gc
import sys
import time

import numpy as np
import polars as pl
import torch

import os
import v2_pipeline as P
PFX = os.environ.get("V8PFX", "v8")

cuts = [int(x) for x in sys.argv[1].split(",")]
import v4_ease
import v3_sasrec
import v6_feat

ease = v4_ease.EaseSource()
sas = v3_sasrec.SasSource()
for cut in cuts:
    out = P.CACHE / f"{PFX}x_{cut}.parquet"
    if out.exists():
        print("ada", out); continue
    t0 = time.time()
    keys = pl.read_parquet(P.CACHE / f"{PFX}_{cut}.parquet", columns=["user_id", "product_id"])
    e = ease.pair_feats(cut, keys); ease.release(); gc.collect(); torch.cuda.empty_cache()
    t1 = time.time()
    lp, gap = sas.score_pairs(cut, keys); sas.release()
    t2 = time.time()
    nw = v6_feat.pair_feats(cut, keys); gc.collect(); torch.cuda.empty_cache()
    f = keys.with_columns(*[pl.Series(k, v.astype(np.float32)) for k, v in e.items()],
                          pl.Series("sas_logp", lp), pl.Series("sas_gap", gap))
    f = f.join(nw, on=["user_id", "product_id"], how="left")
    f.write_parquet(out)
    print(f"v8x {cut}: {f.height:,} baris, kolom {f.columns[2:]} | null ease {f['ease_s'].is_null().mean():.2f} sas {np.isnan(lp).mean():.2f}"
          f" nwb {f['nwb_s'].is_null().mean():.2f} | ease {t1-t0:.0f}s sas {t2-t1:.0f}s nwb {time.time()-t2:.0f}s", flush=True)
