"""Pra-hitung blok fitur untuk frame yang sudah ada di cache. python v4_preblocks.py tag blok1,blok2 [cut:kind ...]"""
import sys, time
import polars as pl
import v2_pipeline as P
import v4_lib as L
import v4_blocks  # noqa
tag, names = sys.argv[1], sys.argv[2].split(",")
jobs = [x.split(":") for x in sys.argv[3:]]
for cut, kind in jobs:
    cut = int(cut)
    f = P.CACHE / (f"{tag}_train_{cut}_{L.NEG}.parquet" if kind == "tr" else f"{tag}_{kind}_{cut}.parquet")
    keys = pl.read_parquet(f, columns=["user_id", "product_id"])
    t = time.time()
    L.add_blocks(keys, names, kind, cut)
    print(f"{cut}:{kind} selesai ({time.time()-t:.0f}s)", flush=True)
