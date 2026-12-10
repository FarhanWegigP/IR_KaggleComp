"""Analisa error v3 (read-only dari cache, CPU saja). Sesi bb.

python bb_v3_error.py [--cut 78] [--score s_blend]
Output: output/bb_v3_error_{cut}.txt
"""
import argparse
import io
import sys
import numpy as np
import polars as pl
import v2_pipeline as P

ap = argparse.ArgumentParser()
ap.add_argument("--cut", type=int, default=78)
ap.add_argument("--score", default="s_blend")
a = ap.parse_args()
cut = a.cut
SRC = ["ui", "cv1", "cv2", "c2b", "b2b", "gp", "tr", "cat", "br"]

buf = io.StringIO()


def out(*x):
    s = " ".join(str(v) for v in x)
    print(s, flush=True)
    buf.write(s + "\n")


cols = ["user_id", "product_id", "nsrc", "is_repeat", "u_n", "u_age", "u_buy", "ui_age", "cat_id", "i_buy7",
        "i_pop_rank", "uc_n", *[f"{s}_r" for s in SRC]]
cand = pl.read_parquet(P.CACHE / f"v3_tgt_{cut}.parquet", columns=cols)
pred = pl.read_parquet(P.CACHE / f"v3_pred_{cut}.parquet")
scores = [c for c in pred.columns if c.startswith("s_")]
cand = cand.join(pred, on=["user_id", "product_id"], how="left")
del pred
for s in scores:
    cand = cand.with_columns(pl.col(s).rank("ordinal", descending=True).over("user_id").cast(pl.Int32).alias(f"rk_{s}"))
RK = f"rk_{a.score}"

tv = P.week_target(cut)
ev, items = P.load()
n_users = tv["user_id"].n_unique()
T = tv.height
cand = cand.join(tv.with_columns(pl.lit(1, pl.Int8).alias("y")), on=["user_id", "product_id"], how="left").with_columns(pl.col("y").fill_null(0))
pos = cand.filter(pl.col("y") == 1)
out(f"=== CUT {cut} | {n_users:,} user pembeli | {T:,} pasangan beli | {cand.height:,} kandidat ({cand.height/n_users:.0f}/user)")
out(f"cand recall {pos.height/T:.4f}")
for s in scores:
    h = pos.filter(pl.col(f"rk_{s}") <= 30)
    out(f"  {s:8s} recall@30 {h.height/T:.4f}  repeat {h.filter(pl.col('is_repeat')==1).height/T:.4f}  explore {h.filter(pl.col('is_repeat')==0).height/T:.4f}")

# ---------- 1. distribusi rank positif
out("\n[1] Posisi pembelian (satuan recall total), skor", a.score)
bins = [(1, 30), (31, 40), (41, 60), (61, 100), (101, 200), (201, 400), (401, 100000)]
for rep in (1, 0):
    p = pos.filter(pl.col("is_repeat") == rep)
    row = " | ".join(f"{lo}-{hi if hi < 100000 else '..'}: {p.filter(pl.col(RK).is_between(lo, hi)).height/T:.4f}" for lo, hi in bins)
    out(f"  {'repeat ' if rep else 'explore'}: {row}")
miss = T - pos.height
rep_all = tv.join(cand.filter(pl.col("is_repeat") == 1).select("user_id", "product_id"), on=["user_id", "product_id"], how="semi").height
out(f"  tidak di kandidat: {miss/T:.4f}")

# ---------- 2. per sumber
out("\n[2] Per sumber: kand/user | recall sumber | unik (hanya sumber ini) | hit@30 dr positif sumber | pos per 1k kand | median rank-src positif")
for s in SRC:
    c = cand.filter(pl.col(f"{s}_r").is_not_null())
    p = c.filter(pl.col("y") == 1)
    if c.height == 0:
        continue
    uniq = p.filter(pl.col("nsrc") == 1).height
    hit = p.filter(pl.col(RK) <= 30).height
    out(f"  {s:4s} {c.height/n_users:6.1f} | {p.height/T:.4f} | {uniq/T:.4f} | {hit/max(p.height,1):.3f} | {1000*p.height/c.height:6.2f} | {p[f'{s}_r'].median()}")

# ---------- 3. kedalaman sumber: recall per tranche rank sumber, dan berapa yg masuk top30 model
out("\n[3] Kedalaman sumber: positif per tranche rank-sumber (recall) / hit@30 di tranche itu")
for s in ["cv1", "cv2", "c2b", "b2b", "gp", "tr", "cat", "br"]:
    p = pos.filter(pl.col(f"{s}_r").is_not_null())
    mx = cand[f"{s}_r"].max()
    if mx is None:
        continue
    edges = [0, 10, 25, 50, 100, 200, 400, 10_000]
    parts = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo >= mx:
            break
        q = p.filter((pl.col(f"{s}_r") > lo) & (pl.col(f"{s}_r") <= hi))
        q1 = q.filter(pl.col("nsrc") == 1)
        parts.append(f"{lo+1}-{min(hi, mx)}: {q.height/T:.4f}/{q.filter(pl.col(RK)<=30).height/T:.4f} (unik {q1.height/T:.4f})")
    out(f"  {s:4s} " + " | ".join(parts))

# ---------- 4. nsrc
out("\n[4] Jumlah sumber: kand/user | presisi | recall | hit@30")
g = cand.group_by("nsrc").agg(pl.len().alias("n"), pl.col("y").sum().alias("p"),
                              ((pl.col("y") == 1) & (pl.col(RK) <= 30)).sum().alias("h")).sort("nsrc")
for r in g.iter_rows(named=True):
    out(f"  {r['nsrc']}: {r['n']/n_users:6.1f} | {r['p']/r['n']:.4f} | {r['p']/T:.4f} | {r['h']/T:.4f}")

# ---------- 5. segmen user
out("\n[5] Segmen user: share pembelian | cand recall | recall@30 | recall@30 bila top-60 (headroom ranking)")
ufeat = cand.group_by("user_id").agg(pl.col("u_n").first(), pl.col("u_age").first(), pl.col("u_buy").first())
seg = ufeat.with_columns(
    pl.when(pl.col("u_n") <= 2).then(pl.lit("a n<=2")).when(pl.col("u_n") <= 8).then(pl.lit("b n3-8"))
      .when(pl.col("u_n") <= 30).then(pl.lit("c n9-30")).otherwise(pl.lit("d n>30")).alias("seg_n"),
    pl.when(pl.col("u_age") <= 1).then(pl.lit("a age<=1")).when(pl.col("u_age") <= 6).then(pl.lit("b age2-6"))
      .when(pl.col("u_age") <= 14).then(pl.lit("c age7-14")).otherwise(pl.lit("d age>=15")).alias("seg_age"),
    pl.when(pl.col("u_buy") > 0).then(pl.lit("pernah beli")).otherwise(pl.lit("belum beli")).alias("seg_buy"))
tvs = tv.join(seg, on="user_id", how="left").join(
    pos.select("user_id", "product_id", RK), on=["user_id", "product_id"], how="left")
for col in ["seg_n", "seg_age", "seg_buy"]:
    gg = tvs.group_by(col).agg(pl.len().alias("t"), pl.col(RK).is_not_null().sum().alias("c"),
                               (pl.col(RK) <= 30).sum().alias("h"), (pl.col(RK) <= 60).sum().alias("h60")).sort(col)
    for r in gg.iter_rows(named=True):
        out(f"  {str(r[col]):12s} share {r['t']/T:.3f} | cand {r['c']/r['t']:.3f} | r@30 {r['h']/r['t']:.3f} | r@60 {r['h60']/r['t']:.3f}")

# ---------- 6. pembelian di luar kandidat: profil item
out("\n[6] Pembelian di luar kandidat (explore miss): profil")
mis = tv.join(cand.select("user_id", "product_id"), on=["user_id", "product_id"], how="anti")
past = ev.filter(pl.col("day") < cut)
ib7 = (past.filter((pl.col("day") >= cut - 7) & (pl.col("buy") == 1)).group_by("product_id").len()
          .sort("len", descending=True).with_row_index("gp_rank", 1).select("product_id", "gp_rank"))
iall = past.group_by("product_id").agg(pl.col("buy").sum().alias("buy_all"), pl.len().alias("n_all"),
                                       pl.col("day").max().alias("last_day"))
mis = (mis.join(ib7, on="product_id", how="left").join(iall, on="product_id", how="left")
          .join(items.select("product_id", "cat_id"), on="product_id", how="left"))
M = mis.height
out(f"  total {M/T:.4f} dari recall")
out(f"  item belum pernah muncul: {mis['n_all'].is_null().sum()/M:.3f} | belum pernah dibeli: {(mis['buy_all'].fill_null(0)==0).sum()/M:.3f}")
for k in [400, 1000, 2000, 5000]:
    out(f"  buy-pop7 rank <= {k}: {(mis['gp_rank'].fill_null(10**9) <= k).sum()/M:.3f}")
# apakah item yang dibeli user di target "dekat" item terakhir user (kategori sama)?
ulast = (past.sort("day").group_by("user_id").agg(pl.col("product_id").last().alias("last_p"))
             .join(items.select(pl.col("product_id").alias("last_p"), pl.col("cat_id").alias("last_cat")), on="last_p", how="left"))
ucats = past.join(items.select("product_id", "cat_id"), on="product_id").select("user_id", "cat_id").unique()
mis = mis.join(ulast, on="user_id", how="left")
same_last = mis.filter(pl.col("cat_id") == pl.col("last_cat"))
empty_id = items.filter(pl.col("cat") == ">>")["cat_id"].unique()
out(f"  kategori kosong: {mis['cat_id'].is_in(empty_id.implode()).sum()/M:.3f} | kategori = kategori item terakhir: {same_last.height/M:.3f}"
    f" | kategori pernah disentuh user: {mis.join(ucats, on=['user_id','cat_id'], how='semi').height/M:.3f}")
# co-buy dalam minggu yang sama: apakah item miss dibeli bersama item lain yang KENA?
bask = tv.group_by("user_id").len().rename({"len": "bsize"})
mis = mis.join(bask, on="user_id")
out("  ukuran keranjang user (miss): " + ", ".join(f"{q}: {mis['bsize'].quantile(q):.0f}" for q in [0.25, 0.5, 0.75, 0.9]))

# ---------- 7. v1 vs v3 per user (cut 78 saja, phase0 = v1)
f1 = P.CACHE / f"phase0_pred_{cut}.parquet"
if f1.exists():
    out("\n[7] v1 (phase0) vs v3 per pembelian")
    v1 = pl.read_parquet(f1, columns=["user_id", "product_id", "pred_rank"])
    cmp_ = (tv.join(v1.filter(pl.col("pred_rank") <= 30).select("user_id", "product_id", pl.lit(1).alias("h1")), on=["user_id", "product_id"], how="left")
              .join(pos.filter(pl.col(RK) <= 30).select("user_id", "product_id", pl.lit(1).alias("h3"), "is_repeat"), on=["user_id", "product_id"], how="left")
              .with_columns(pl.col("h1").fill_null(0), pl.col("h3").fill_null(0)))
    out(f"  v1 {cmp_['h1'].sum()/T:.4f} | v3 {cmp_['h3'].sum()/T:.4f} | hanya v1 {((cmp_['h1']==1)&(cmp_['h3']==0)).sum()/T:.4f} | hanya v3 {((cmp_['h1']==0)&(cmp_['h3']==1)).sum()/T:.4f}")
    # union-oracle via slot: ambil top30 v3 diganti sebagian dgn v1? cek berapa yang hilang dari v1 tapi kandidatnya ada di v3
    lost = cmp_.filter((pl.col("h1") == 1) & (pl.col("h3") == 0)).join(pos.select("user_id", "product_id", RK, "is_repeat"), on=["user_id", "product_id"], how="left")
    out(f"  yg hilang dr v1: masih di kandidat v3 {lost[RK].is_not_null().sum()/max(lost.height,1):.3f}, median rank v3 {lost[RK].median()}, repeat {lost['is_repeat'].fill_null(0).mean():.3f}")

# ---------- 8. blend weight lgb/xgb
if "s_lgb" in scores and "s_xgb" in scores:
    out("\n[8] Bobot blend rank-normalized (w*lgb + (1-w)*xgb)")
    c2 = cand.select("user_id", "y", "is_repeat",
                     (pl.col("s_lgb").rank("average").over("user_id") / pl.len().over("user_id")).alias("a"),
                     (pl.col("s_xgb").rank("average").over("user_id") / pl.len().over("user_id")).alias("b"))
    for w in [0.0, 0.3, 0.5, 0.7, 1.0]:
        c3 = c2.with_columns((w * pl.col("a") + (1 - w) * pl.col("b")).alias("z"))
        h = c3.filter(pl.col("z").rank("ordinal", descending=True).over("user_id") <= 30)["y"].sum()
        out(f"  w={w:.1f}: {h/T:.4f}")

(P.OUT_DIR / f"bb_v3_error_{cut}.txt").write_text(buf.getvalue(), encoding="utf-8")
print("tulis", P.OUT_DIR / f"bb_v3_error_{cut}.txt")
