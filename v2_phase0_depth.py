"""Fase 0b: headroom sumber kandidat. Untuk pembelian yang TIDAK ada di kandidat v1 (cut 78),
cek apakah bisa ditangkap kalau sumber diperdalam / diganti.  python v2_phase0_depth.py"""
import time
import polars as pl
import v2_pipeline as P

CUT = 78
T = time.time()
ev, items = P.load()
ITEM_F = P.item_f()
hist = ev.filter(pl.col("day") < CUT)
tv = P.week_target(CUT)
N = tv.height
va = pl.read_parquet(P.CACHE / f"phase0_pred_{CUT}.parquet").select("user_id", "product_id", "pred_rank")
t = tv.join(va, on=["user_id", "product_id"], how="left")
miss = t.filter(pl.col("pred_rank").is_null()).select("user_id", "product_id")
print(f"tidak di kandidat: {miss.height:,} ({miss.height/N:.1%})")
lines = []
def rep(name, df_rank, ks):
    """df_rank: (user_id, product_id, rk) untuk pasangan miss. Laporkan % miss yang tertangkap di rk<=k."""
    m = miss.join(df_rank, on=["user_id", "product_id"], how="left")
    s = "  ".join(f"@{k}:{(m['rk'] <= k).fill_null(False).sum()/N:.3f}" for k in ks)
    print(f"{name:45s} {s}   (dalam satuan recall total)", flush=True)

# 1) popularitas global berbasis KLIK / beli / cart, berbagai jendela
for nm, expr, win in [("pop beli 7h", pl.col("buy"), 7), ("pop klik 7h", pl.lit(1), 7), ("pop klik 3h", pl.lit(1), 3),
                      ("pop klik 1h", pl.lit(1), 1), ("pop cart 7h", pl.col("cart"), 7),
                      ("pop klik+3cart+6beli 7h", 1 + 3 * pl.col("cart") + 6 * pl.col("buy"), 7)]:
    pop = (hist.filter(pl.col("day") >= CUT - win).group_by("product_id").agg(expr.sum().alias("s"))
               .with_columns(pl.col("s").rank("ordinal", descending=True).alias("rk")).select("product_id", "rk"))
    m = miss.join(pop, on="product_id", how="left")
    print(f"{nm:45s} " + "  ".join(f"@{k}:{(m['rk'] <= k).fill_null(False).sum()/N:.3f}" for k in [150, 300, 500, 1000, 2000]), flush=True)

# 2) popularitas KLIK dalam kategori (cat_id) yang pernah dilihat user, rank dalam kategori
uh = hist.join(tv.select("user_id").unique(), on="user_id", how="semi")
ucat = uh.join(ITEM_F, on="product_id").select("user_id", "cat_id").unique()
for nm, expr in [("cat-pop klik 7h", pl.lit(1)), ("cat-pop beli 14h", pl.col("buy"))]:
    win = 7 if "klik" in nm else 14
    cp = (hist.filter(pl.col("day") >= CUT - win).join(ITEM_F, on="product_id").group_by("cat_id", "product_id")
              .agg(expr.sum().alias("s")).filter(pl.col("s") > 0)
              .with_columns(pl.col("s").rank("ordinal", descending=True).over("cat_id").alias("rk")))
    m = miss.join(ITEM_F.select("product_id", "cat_id"), on="product_id", how="left") \
            .join(ucat.with_columns(pl.lit(1).alias("uc")), on=["user_id", "cat_id"], how="left") \
            .join(cp.select("cat_id", "product_id", "rk"), on=["cat_id", "product_id"], how="left") \
            .with_columns(pl.when(pl.col("uc") == 1).then(pl.col("rk")).alias("rk"))
    print(f"{nm + ' (kat dilihat user)':45s} " + "  ".join(f"@{k}:{(m['rk'] <= k).fill_null(False).sum()/N:.3f}" for k in [30, 50, 100, 200, 500]), flush=True)

# 3) co-visitation lebih dalam: SEMUA item riwayat user sebagai pemicu, jendela & bobot beda
def covis(window_days, gap, weight, topk_item, max_per_day=30, lookback=56):
    x = hist.filter(pl.col("day") >= CUT - lookback).select("user_id", "day", "product_id", "cart", "buy")
    x = x.join(x.group_by("user_id", "day").len().filter(pl.col("len") <= max_per_day), on=["user_id", "day"], how="semi")
    a = x.select("user_id", "day", "product_id")
    b = x.select("user_id", pl.col("day").alias("d2"), pl.col("product_id").alias("p2"), "cart", "buy")
    j = a.join(b, on="user_id").filter(((pl.col("d2") - pl.col("day")).abs() <= gap) & (pl.col("product_id") != pl.col("p2")))
    w = {"uniform": pl.lit(1.0), "type": 1 + 3 * pl.col("cart") + 6 * pl.col("buy"),
         "type_rec": (1 + 3 * pl.col("cart") + 6 * pl.col("buy")) * (1 + (pl.col("day") - (CUT - lookback)) / lookback)}[weight]
    cv = (j.group_by("product_id", "p2").agg(w.sum().alias("w"))
            .sort("w", descending=True).group_by("product_id").head(topk_item))
    return cv

def user_scores(cv, ntrig):
    last = (uh.group_by("user_id", "product_id").agg(pl.col("day").max().alias("d"))
              .sort(["user_id", "d"], descending=[False, True]).group_by("user_id").head(ntrig)
              .with_columns((1.0 / (1 + (CUT - pl.col("d")) / 7)).alias("tw")))
    s = (last.join(cv, on="product_id").group_by("user_id", "p2")
             .agg((pl.col("w") * pl.col("tw")).sum().alias("sc"))
             .rename({"p2": "product_id"})
             .with_columns(pl.col("sc").rank("ordinal", descending=True).over("user_id").alias("rk")))
    return s.select("user_id", "product_id", "rk")

for (win, gap, wt, tk, ntrig, lb) in [(None, 0, "uniform", 30, 10, 28),
                                      (None, 0, "uniform", 100, 1000, 28),
                                      (None, 1, "type", 100, 1000, 56),
                                      (None, 3, "type_rec", 100, 1000, 56)]:
    t1 = time.time()
    cv = covis(win, gap, wt, tk, lookback=lb)
    s = user_scores(cv, ntrig)
    rep(f"covis gap{gap} {wt} top{tk}/item trig{ntrig} lb{lb}", s, [100, 200, 500, 1000])
    print(f"   ({time.time()-t1:.0f}s, {s.height/ tv['user_id'].n_unique():.0f} kand/user)", flush=True)
    del cv, s

# 4) click->buy & buy->buy lebih dalam
for nm, src_buy in [("click->buy gap0-3 top100/item trigALL", False), ("buy->buy gap0-14 top100/item trigALL", True)]:
    a = hist.filter(pl.col("day") >= CUT - 56)
    if src_buy:
        a = a.filter(pl.col("buy") == 1)
    a = a.select("user_id", "day", "product_id")
    bb = hist.filter((pl.col("day") >= CUT - 56) & (pl.col("buy") == 1)).select("user_id", pl.col("day").alias("d2"), pl.col("product_id").alias("p2"))
    gap = 14 if src_buy else 3
    cv = (a.join(bb, on="user_id").filter((pl.col("d2") - pl.col("day")).is_between(0 if not src_buy else -gap, gap) & (pl.col("product_id") != pl.col("p2")))
            .group_by("product_id", "p2").agg(pl.len().cast(pl.Float64).alias("w"))
            .sort("w", descending=True).group_by("product_id").head(100))
    rep(nm, user_scores(cv, 1000), [40, 100, 200, 500])

# 5) user-KNN sederhana: item yang DIBELI user lain yang overlap item dengan user ini (28 hari)
print(f"\ntotal {time.time()-T:.0f}s")
