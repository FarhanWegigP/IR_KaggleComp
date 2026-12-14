"""v9: bobot RRF FINAL7 berbeda utk item repeat vs explore. Pengali per kelompok sumber (gbdt/nwb/mlp) utk item explore.
Setel di satu cut, uji di cut lain (silang 71<->78)."""
import itertools
import numpy as np, polars as pl
import v2_pipeline as P
from v9_segblend import sources, SRC, W7, GRP

MULT = [0.6, 0.8, 1.0, 1.25, 1.6]


class Cut:
    def __init__(self, cut):
        d = None
        for i, x in enumerate(sources(cut)):
            x = (x.with_columns(pl.col("s").rank("ordinal", descending=True).over("user_id").alias(f"r{i}"))
                  .filter(pl.col(f"r{i}") <= 300).select("user_id", "product_id", pl.col(f"r{i}").cast(pl.Float32)))
            d = x if d is None else d.join(x, on=["user_id", "product_id"], how="full", coalesce=True)
        tv = P.week_target(cut).with_columns(pl.lit(1, pl.Int8).alias("y"))
        rep = pl.read_parquet(P.CACHE / f"v8_{cut}.parquet", columns=["user_id", "product_id", "is_rep"])
        d = (d.join(tv, on=["user_id", "product_id"], how="left").join(rep, on=["user_id", "product_id"], how="left")
              .with_columns(pl.col("y").fill_null(0), pl.col("is_rep").fill_null(0)).sort("user_id"))
        self.R = np.nan_to_num(1.0 / (20 + d.select([f"r{i}" for i in range(len(SRC))]).to_numpy().astype(np.float32)), nan=0.0)
        self.y = d["y"].to_numpy(); self.rep = d["is_rep"].to_numpy() == 1
        uid = d["user_id"].to_numpy()
        self.st = np.r_[0, np.flatnonzero(np.diff(uid)) + 1]
        self.ui = np.repeat(np.arange(len(self.st)), np.diff(np.r_[self.st, len(uid)]))
        self.uid = uid; self.ntot = tv.height

    def score(self, m, rscale=1.0):
        we = W7.copy()
        for (g, idx), f in zip(GRP.items(), m):
            we[idx] *= f
        return np.where(self.rep, rscale * (self.R @ W7), self.R @ we)

    def hits(self, s):
        o = np.lexsort((-s, self.ui))
        pos = np.arange(len(o)) - self.st[self.ui[o]]
        top = o[pos < 30]
        return self.y[top].sum(), top


cs = {c: Cut(c) for c in (71, 78)}
base = {c: cs[c].hits(cs[c].score((1, 1, 1)))[0] for c in cs}
print("base", {c: round(base[c] / cs[c].ntot, 4) for c in cs})
grid = list(itertools.product(MULT, MULT, MULT, [0.8, 1.0, 1.25]))
res = {c: {} for c in cs}
for c in cs:
    for g in grid:
        res[c][g] = cs[c].hits(cs[c].score(g[:3], g[3]))[0]
for a, b in ((71, 78), (78, 71)):
    best = max(grid, key=lambda g: res[a][g])
    print(f"setel {a}: best {best} {a}:{(res[a][best]-base[a])/cs[a].ntot:+.4f} -> uji {b}: {(res[b][best]-base[b])/cs[b].ntot:+.4f}")
both = max(grid, key=lambda g: min(res[71][g] - base[71], res[78][g] - base[78]))
print("maks-min kedua cut:", both, {c: round((res[c][both] - base[c]) / cs[c].ntot, 4) for c in cs})
