"""v9 TE: target encoding temporal (bebas bocor) sebagai fitur tambahan v8b (--addf te).

Untuk cut c, anchor a in {c-7, c-14, c-21, c-28} (jendela label [a, a+7) selalu < c):
  touch T_a = (u,i) dengan event di [a-14, a);  buy B_a = (u,i) beli di [a, a+7)
item:  te_rconv  = P(beli minggu depan | disentuh 14 hari terakhir)  (dismoothing)
       te_cconv  = idem, khusus pasangan yang di-cart
       te_newfrac= porsi pembeli item yang belum pernah menyentuhnya sebelum a
       te_nb     = log jumlah pembeli (semua anchor)
       te_rconv1 = te_rconv anchor terbaru saja
user:  te_urep   = porsi pembelian user (sepanjang riwayat < c) yang repeat
       te_uconv  = P(user beli item yang disentuh | disentuh), semua anchor
       te_unb    = log jumlah pembelian user
Output: cache/{PFX}te_{cut}.parquet keyed (user_id, product_id) = kandidat v8.
"""
import math
import os
import sys
import time

import polars as pl

import v2_pipeline as P

PFX = os.environ.get("V8PFX", "v8")


def build(ev, cut):
    t0 = time.time()
    h = ev.filter(pl.col("day") < cut).select("user_id", "product_id", "day", "cart", "buy")
    first = h.group_by("user_id", "product_id").agg(pl.col("day").min().alias("fd"))
    it_rows, us_rows = [], []
    for k, a in enumerate((cut - 7, cut - 14, cut - 21, cut - 28)):
        w = h.filter(pl.col("day").is_between(a - 14, a - 1))
        T = w.group_by("user_id", "product_id").agg(pl.col("cart").max().alias("ct"))
        B = h.filter(pl.col("day").is_between(a, a + 6) & (pl.col("buy") == 1)).select("user_id", "product_id").unique()
        TB = T.join(B.with_columns(pl.lit(1).alias("b")), on=["user_id", "product_id"], how="left").with_columns(pl.col("b").fill_null(0))
        ist = TB.group_by("product_id").agg(pl.len().alias("rt"), pl.col("b").sum().alias("rb"),
                                            pl.col("ct").sum().alias("ctn"), (pl.col("b") * pl.col("ct")).sum().alias("cb"))
        Bn = B.join(first, on=["user_id", "product_id"], how="left").with_columns(
            (pl.col("fd").is_null() | (pl.col("fd") >= a)).cast(pl.Int32).alias("new"))
        bst = Bn.group_by("product_id").agg(pl.len().alias("nb"), pl.col("new").sum().alias("nn"))
        x = ist.join(bst, on="product_id", how="full", coalesce=True).fill_null(0).with_columns(pl.lit(k).alias("k"))
        it_rows.append(x)
        ust = TB.group_by("user_id").agg(pl.len().alias("ut"), pl.col("b").sum().alias("ub"))
        us_rows.append(ust)
    I = pl.concat(it_rows)
    g0 = I.select(pl.col("rb").sum() / pl.col("rt").sum()).item()
    gc_ = I.select(pl.col("cb").sum() / pl.col("ctn").sum().clip(1)).item()
    m = 20.0
    agg = I.group_by("product_id").agg(*[pl.col(c).sum() for c in ("rt", "rb", "ctn", "cb", "nb", "nn")])
    last = I.filter(pl.col("k") == 0).select("product_id", ((pl.col("rb") + g0 * m) / (pl.col("rt") + m)).log().cast(pl.Float32).alias("te_rconv1"))
    item = agg.with_columns(
        ((pl.col("rb") + g0 * m) / (pl.col("rt") + m)).log().cast(pl.Float32).alias("te_rconv"),
        ((pl.col("cb") + gc_ * 5) / (pl.col("ctn") + 5)).log().cast(pl.Float32).alias("te_cconv"),
        ((pl.col("nn") + 0.7 * 5) / (pl.col("nb") + 5)).cast(pl.Float32).alias("te_newfrac"),
        pl.col("nb").log1p().cast(pl.Float32).alias("te_nb"),
    ).select("product_id", "te_rconv", "te_cconv", "te_newfrac", "te_nb").join(last, on="product_id", how="left")
    item = item.with_columns(pl.col("te_rconv1").fill_null(math.log(g0)))
    U = pl.concat(us_rows).group_by("user_id").agg(pl.col("ut").sum(), pl.col("ub").sum())
    u0 = U.select(pl.col("ub").sum() / pl.col("ut").sum()).item()
    U = U.select("user_id", ((pl.col("ub") + u0 * 10) / (pl.col("ut") + 10)).log().cast(pl.Float32).alias("te_uconv"))
    # porsi repeat pembelian user: beli (u,i,d) dgn sentuhan (u,i) di hari < d
    bu = h.filter(pl.col("buy") == 1).select("user_id", "product_id", "day").unique().join(first, on=["user_id", "product_id"])
    ur = bu.group_by("user_id").agg(((pl.col("fd") < pl.col("day")).sum() + 0.3 * 2).truediv(pl.len() + 2).cast(pl.Float32).alias("te_urep"),
                                    pl.len().log1p().cast(pl.Float32).alias("te_unb"))
    cand = pl.read_parquet(P.CACHE / f"{PFX}_{cut}.parquet", columns=["user_id", "product_id"])
    out = (cand.join(item, on="product_id", how="left").join(U, on="user_id", how="left").join(ur, on="user_id", how="left")
               .with_columns(pl.col("te_uconv").fill_null(math.log(u0)), pl.col("te_urep").fill_null(0.3), pl.col("te_unb").fill_null(0.0),
                             *[pl.col(c).fill_null(v) for c, v in (("te_cconv", math.log(gc_)), ("te_newfrac", 0.7), ("te_nb", 0.0))]))
    out.write_parquet(P.CACHE / f"{PFX}te_{cut}.parquet")
    print(f"{PFX}te {cut}: {out.height:,} baris, null rconv {out['te_rconv'].null_count() / out.height:.3f}, "
          f"g0 {g0:.4f} u0 {u0:.4f} [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    ev, _ = P.load()
    for c in sys.argv[1].split(","):
        build(ev, int(c))
