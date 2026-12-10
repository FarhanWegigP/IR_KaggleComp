"""Permintaan sesi 1e (read-only, CPU). Sesi bb.

(1) positif explore rank 31-100 (s_xgb) vs negatif rank 1-30: beda fitur.
(2) user u_age>=15 di cut 78: % pembelian di top-N terlaris (7 hari / 2 hari) & kategori dominan.
Output: output/bb_peer_req_{cut}.txt
"""
import io
import numpy as np
import polars as pl
import v2_pipeline as P

cut = 78
buf = io.StringIO()


def out(*x):
    s = " ".join(str(v) for v in x)
    print(s, flush=True)
    buf.write(s + "\n")


FEATS = ["nsrc", "cv1_r", "cv2_r", "c2b_r", "b2b_r", "gp_r", "cat_r", "br_r", "i_buy7", "i_buy7_share", "i_trend3_14",
         "i_conv14", "i_prior_frac", "i_pop_rank", "i_cat_rank", "same_cat_last", "same_cat1_last", "same_brand_last",
         "uc_frac", "uc1_frac", "ub_frac", "price_ratio_last", "price_ratio", "price_z", "i_last_buy_age", "i_first_age",
         "u_n", "u_age", "u_explore_rate"]
cand = pl.read_parquet(P.CACHE / f"v3_tgt_{cut}.parquet", columns=["user_id", "product_id", "is_repeat", *FEATS])
pred = pl.read_parquet(P.CACHE / f"v3_pred_{cut}.parquet", columns=["user_id", "product_id", "s_xgb"])
cand = cand.join(pred, on=["user_id", "product_id"], how="left").with_columns(
    pl.col("s_xgb").rank("ordinal", descending=True).over("user_id").cast(pl.Int32).alias("rk"))
del pred
tv = P.week_target(cut)
T = tv.height
cand = cand.join(tv.with_columns(pl.lit(1, pl.Int8).alias("y")), on=["user_id", "product_id"], how="left").with_columns(pl.col("y").fill_null(0))

# ---------------------------------------------------------------- (1)
out(f"=== (1) CUT {cut}, skor s_xgb: positif explore rank 31-100 (A) vs negatif rank 1-30 (B)")
A = cand.filter((pl.col("y") == 1) & (pl.col("is_repeat") == 0) & pl.col("rk").is_between(31, 100))
B = cand.filter((pl.col("y") == 0) & (pl.col("rk") <= 30))
Bx = B.filter(pl.col("is_repeat") == 0)
C = cand.filter((pl.col("y") == 1) & (pl.col("is_repeat") == 0) & (pl.col("rk") <= 30))
# subset negatif dari user yang SAMA dengan A (perbandingan dalam-user, relevan untuk ranking)
Bs = Bx.join(A.select("user_id").unique(), on="user_id", how="semi")
out(f"A={A.height:,} | B={B.height:,} (explore-neg {Bx.height:,}, dari user A {Bs.height:,}) | C (pos explore top30)={C.height:,}")
out("AUC = P(fitur A > fitur B-user-sama), 0.5 = tidak beda; >0.5 A lebih besar. Rank sumber null -> 9999 (tidak diusulkan).")
out(f"{'fitur':18s} {'%ada A':>7s} {'%ada Bs':>7s} | {'med A':>9s} {'med Bs':>9s} {'med C':>9s} | {'mean A':>9s} {'mean Bs':>9s} | AUC(A vs Bs)")


def auc(a, b):
    a = a[~np.isnan(a)]; b = b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    allv = np.concatenate([a, b])
    from scipy.stats import rankdata
    r = rankdata(allv)
    return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))


rows = []
for f in FEATS:
    isr = f.endswith("_r") and f != "nsrc"
    def arr(df):
        s = df[f].cast(pl.Float64)
        return (s.fill_null(9999.0) if isr else s).to_numpy()
    pa = A[f].is_not_null().mean(); pb = Bs[f].is_not_null().mean()
    ma, mb, mc = A[f].median(), Bs[f].median(), C[f].median()
    ea, eb = A[f].cast(pl.Float64).mean(), Bs[f].cast(pl.Float64).mean()
    au = auc(arr(A), arr(Bs))
    rows.append((abs(au - 0.5) if au == au else 0, f, pa, pb, ma, mb, mc, ea, eb, au))
fmt = lambda v: f"{v:9.3f}" if isinstance(v, (int, float)) and v is not None else f"{str(v):>9s}"
for _, f, pa, pb, ma, mb, mc, ea, eb, au in sorted(rows, reverse=True):
    out(f"{f:18s} {pa:7.2f} {pb:7.2f} | {fmt(ma)} {fmt(mb)} {fmt(mc)} | {fmt(ea)} {fmt(eb)} | {au:.3f}")

# kombinasi sumber: proporsi diusulkan tiap sumber
out("\nProporsi diusulkan tiap sumber (A / Bs / C):")
for s in ["cv1", "cv2", "c2b", "b2b", "gp", "cat", "br"]:
    out(f"  {s:4s} {A[s+'_r'].is_not_null().mean():.3f} / {Bs[s+'_r'].is_not_null().mean():.3f} / {C[s+'_r'].is_not_null().mean():.3f}")
out("Hanya gp (tanpa sumber personal lain): A {:.3f} / Bs {:.3f}".format(
    *[(d.filter(pl.col("gp_r").is_not_null() & pl.all_horizontal([pl.col(s + "_r").is_null() for s in ["cv1", "cv2", "c2b", "b2b", "cat", "br"]])).height / d.height) for d in (A, Bs)]))

# ---------------------------------------------------------------- (2)
out(f"\n=== (2) CUT {cut}: user u_age>=15 (u_age dari v3_tgt)")
uage = cand.group_by("user_id").agg(pl.col("u_age").first())
del cand
ev, items = P.load()
past = ev.filter(pl.col("day") < cut)
tvs = tv.join(uage, on="user_id", how="left")
grp = {"u_age>=15": tvs.filter(pl.col("u_age") >= 15), "u_age<15": tvs.filter(pl.col("u_age") < 15), "semua": tvs}


def pop_rank(days, w="buy"):
    return (past.filter((pl.col("day") >= cut - days) & (pl.col(w) == 1)).group_by("product_id").len()
               .sort(["len", "product_id"], descending=[True, False]).with_row_index("r", 1).select("product_id", pl.col("r").alias(f"r_{w}{days}")))


rk = pop_rank(7).join(pop_rank(2), on="product_id", how="full", coalesce=True).join(
    pop_rank(14), on="product_id", how="full", coalesce=True).join(pop_rank(7, "click"), on="product_id", how="full", coalesce=True)
it = items.select("product_id", "cat_id", "cat1_id", "brand_id", (pl.col("cat") == ">>").alias("cat_empty"))
# kategori dominan riwayat user (berdasarkan jumlah baris event), juga versi tanpa kategori kosong
ucat = past.select("user_id", "product_id", "buy").join(it, on="product_id", how="left")
def dom(df, col, name):
    return (df.group_by("user_id", col).len().sort(["user_id", "len", col], descending=[False, True, False])
              .group_by("user_id").first().select("user_id", pl.col(col).alias(name)))
dcat = dom(ucat, "cat_id", "dom_cat")
dcat_ne = dom(ucat.filter(~pl.col("cat_empty")), "cat_id", "dom_cat_ne")
dcat1 = dom(ucat.filter(~pl.col("cat_empty")), "cat1_id", "dom_cat1_ne")
dbr = dom(ucat.filter(pl.col("brand_id").is_not_null()), "brand_id", "dom_br")
touched = ucat.select("user_id", "cat_id").unique()
touched1 = ucat.select("user_id", "cat1_id").unique()
# rank item dalam kategorinya (beli 7 hari)
cpop = (past.filter((pl.col("day") >= cut - 7) & (pl.col("buy") == 1)).group_by("product_id").len()
            .join(it.select("product_id", "cat_id"), on="product_id")
            .with_columns(pl.col("len").rank("ordinal", descending=True).over("cat_id").alias("r_incat")).select("product_id", "r_incat"))

for name, g in grp.items():
    n = g.height
    d = (g.join(rk, on="product_id", how="left").join(it, on="product_id", how="left")
          .join(dcat, on="user_id", how="left").join(dcat_ne, on="user_id", how="left").join(dcat1, on="user_id", how="left")
          .join(dbr, on="user_id", how="left").join(cpop, on="product_id", how="left"))
    rep = g.join(past.select("user_id", "product_id").unique(), on=["user_id", "product_id"], how="semi").height
    out(f"\n[{name}] {n:,} pembelian ({n/T:.3f} dari total), {g['user_id'].n_unique():,} user, repeat {rep/n:.3f}")
    for col in ["r_buy7", "r_buy2", "r_buy14", "r_click7"]:
        out(f"  {col:9s} " + " | ".join(f"top{k}: {(d[col].fill_null(10**9) <= k).mean():.3f}" for k in [30, 100, 200, 400, 1000, 2000, 5000])
            + f" | tak ada: {d[col].is_null().mean():.3f}")
    out(f"  kategori item kosong: {d['cat_empty'].fill_null(True).mean():.3f}")
    out(f"  = kategori dominan (termasuk kosong): {(d['cat_id'] == d['dom_cat']).fill_null(False).mean():.3f}"
        f" | = kat dominan non-kosong: {(d['cat_id'] == d['dom_cat_ne']).fill_null(False).mean():.3f}"
        f" | = cat1 dominan non-kosong: {(d['cat1_id'] == d['dom_cat1_ne']).fill_null(False).mean():.3f}"
        f" | = brand dominan: {(d['brand_id'] == d['dom_br']).fill_null(False).mean():.3f}")
    ne = d.filter(~pl.col("cat_empty").fill_null(True))
    out(f"  dari item berkategori: = kat dominan non-kosong {(ne['cat_id'] == ne['dom_cat_ne']).fill_null(False).mean():.3f}"
        f" | kat pernah disentuh {g.join(it, on='product_id').filter(~pl.col('cat_empty')).join(touched, on=['user_id','cat_id'], how='semi').height/max(ne.height,1):.3f}"
        f" | cat1 pernah disentuh {g.join(it, on='product_id').filter(~pl.col('cat_empty')).join(touched1, on=['user_id','cat1_id'], how='semi').height/max(ne.height,1):.3f}")
    sd = d.filter((pl.col("cat_id") == pl.col("dom_cat_ne")).fill_null(False))
    if sd.height:
        out("  item di kat dominan, rank dlm kategori (beli 7h): " + " | ".join(
            f"top{k}: {(sd['r_incat'].fill_null(10**9) <= k).mean():.3f}" for k in [10, 30, 50, 100]))
    out("  (gp top-N & kat dominan non-kosong) union: " + " | ".join(
        f"gp{k}: {((d['r_buy7'].fill_null(10**9) <= k) | (d['cat_id'] == d['dom_cat_ne']).fill_null(False)).mean():.3f}" for k in [200, 400, 1000]))

(P.OUT_DIR / f"bb_peer_req_{cut}.txt").write_text(buf.getvalue(), encoding="utf-8")
print("tulis", P.OUT_DIR / f"bb_peer_req_{cut}.txt")
