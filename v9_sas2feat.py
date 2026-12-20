"""v9: fitur SASRec seed kedua (SAS_TAG=b) untuk kandidat {PFX}_{cut} -> cache/{PFX}s2_{cut}.parquet (sas2_logp, sas2_gap).
Pakai: SAS_TAG=b V8PFX=v8 python v9_sas2feat.py 57,60,...  (model dilatih otomatis kalau belum ada)"""
import gc, os, sys, time
import numpy as np, polars as pl, torch
import v2_pipeline as P, v3_sasrec

PFX = os.environ.get("V8PFX", "v8")
assert v3_sasrec.SAS_TAG, "set SAS_TAG"
sas = v3_sasrec.SasSource()
for cut in [int(c) for c in sys.argv[1].split(",")]:
    out = P.CACHE / f"{PFX}{os.environ.get('S2SUF', 's2')}_{cut}.parquet"
    if out.exists():
        continue
    t0 = time.time()
    keys = pl.read_parquet(P.CACHE / f"{PFX}_{cut}.parquet", columns=["user_id", "product_id"])
    lp, gap = sas.score_pairs(cut, keys); sas.release()
    keys.with_columns(pl.Series("sas2_logp", lp.astype(np.float32)), pl.Series("sas2_gap", gap.astype(np.float32))).write_parquet(out)
    print(f"{PFX} cut {cut}: {keys.height:,} pasangan, nan {np.isnan(lp).mean():.3f} [{time.time() - t0:.0f}s]", flush=True)
    gc.collect(); torch.cuda.empty_cache()
