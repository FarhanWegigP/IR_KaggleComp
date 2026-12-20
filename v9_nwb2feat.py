"""v9: fitur NWB dari model seed kedua (h12) untuk kandidat {PFX}_{cut} -> cache/{PFX}n2_{cut}.parquet (kolom nwb2_*).
Pakai: V8PFX=v8 python v9_nwb2feat.py 57,60,64,67,71,74,78,85"""
import gc, os, sys, time
import polars as pl, torch
import v2_pipeline as P, v6_feat

PFX = os.environ.get("V8PFX", "v8")
for cut in [int(c) for c in sys.argv[1].split(",")]:
    out = P.CACHE / f"{PFX}n2_{cut}.parquet"
    if out.exists():
        continue
    t0 = time.time()
    keys = pl.read_parquet(P.CACHE / f"{PFX}_{cut}.parquet", columns=["user_id", "product_id"])
    f = v6_feat.pair_feats(cut, keys, exp="h12")
    f = f.rename({c: c.replace("nwb_", "nwb2_") for c in f.columns if c.startswith("nwb_")})
    f.write_parquet(out)
    print(f"{PFX} cut {cut}: {f.height:,} pasangan, null {f['nwb2_s'].is_null().mean():.3f} [{time.time() - t0:.0f}s]", flush=True)
    del f; gc.collect(); torch.cuda.empty_cache()
