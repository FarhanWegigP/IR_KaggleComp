"""Covariate shift: user test (cut 85) vs user validasi (cut 71/78) + pola harian. Sesi bb, read-only, CPU.

Ide: user sample_submission = (kemungkinan) user yang membeli di minggu test & punya riwayat.
Bandingkan profil mereka di cut 85 dengan pembeli minggu validasi di cut 71/78, lalu
taksir recall test v1 = rata-rata recall segmen validasi, dibobot komposisi segmen test.
Output: output/bb_shift.txt
"""
import io
import polars as pl
import v2_pipeline as P

buf = io.StringIO()


def out(*x):
    s = " ".join(str(v) for v in x)
    print(s, flush=True)
    buf.write(s + "\n")


ev, items = P.load()
DAY0 = P.DAY0 if hasattr(P, "DAY0") else None

# ---------------------------------------------------------------- pola harian
out("=== Pola harian (pembeli unik / baris buy / user aktif) ===")
d = (ev.group_by("day").agg(pl.col("buy").sum().alias("buys"), pl.col("user_id").filter(pl.col("buy") == 1).n_unique().alias("buyers"),
                            pl.col("user_id").n_unique().alias("active"), pl.col("cart").sum().alias("carts")).sort("day"))
import datetime as dt
d0 = dt.date(2024, 10, 1)
for r in d.iter_rows(named=True):
    dd = d0 + dt.timedelta(days=int(r["day"]))
    out(f"  {dd} {dd.strftime('%a')} d{r['day']:2d}  buys {r['buys']:6d}  buyers {r['buyers']:6d}  active {r['active']:6d}  carts {r['carts']:6d}  buy/active {r['buys']/r['active']:.3f}")

# ---------------------------------------------------------------- profil user
def profile(cut, users):
    past = ev.filter(pl.col("day") < cut).join(users.to_frame("user_id"), on="user_id", how="semi")
    u = past.group_by("user_id").agg(
        (cut - pl.col("day").max()).alias("gap"),
        pl.len().alias("n"),
        pl.col("buy").sum().alias("nbuy"),
        pl.col("product_id").n_unique().alias("nitems"),
        pl.col("day").n_unique().alias("ndays"),
        (pl.col("day") >= cut - 7).sum().alias("n7"),
        ((pl.col("cart") == 1) & (pl.col("day") >= cut - 7)).sum().alias("cart7"),
    )
    # cart pending (cart tanpa buy setelahnya) dalam 7 hari terakhir
    cp = (past.filter(pl.col("day") >= cut - 7).group_by("user_id", "product_id")
              .agg(pl.col("cart").max().alias("c"), pl.col("buy").max().alias("b"))
              .filter((pl.col("c") == 1) & (pl.col("b") == 0)).group_by("user_id").len().rename({"len": "cpend"}))
    u = u.join(cp, on="user_id", how="left").with_columns(pl.col("cpend").fill_null(0))
    return u.with_columns(
        pl.when(pl.col("gap") <= 1).then(pl.lit("1 gap1")).when(pl.col("gap") <= 3).then(pl.lit("2 gap2-3"))
          .when(pl.col("gap") <= 7).then(pl.lit("3 gap4-7")).when(pl.col("gap") <= 14).then(pl.lit("4 gap8-14"))
          .otherwise(pl.lit("5 gap15+")).alias("sg"),
        pl.when(pl.col("n") <= 2).then(pl.lit("a n<=2")).when(pl.col("n") <= 8).then(pl.lit("b n3-8"))
          .when(pl.col("n") <= 30).then(pl.lit("c n9-30")).otherwise(pl.lit("d n>30")).alias("sn"))


test_users = P.sub_users()
prof = {"test85": profile(85, test_users)}
tvs = {}
for c in [64, 71, 78]:
    tv = P.week_target(c)
    tvs[c] = tv
    prof[f"val{c}"] = profile(c, tv["user_id"].unique())

out("\n=== Sanity: apakah user test = pembeli minggu test? ===")
for c in [57, 64, 71, 78]:
    out(f"  cut {c}: pembeli ber-riwayat {P.week_target(c)['user_id'].n_unique():,}")
out(f"  test: {test_users.len():,} user sample_submission")
last7 = ev.filter(pl.col("day") >= 78)
out(f"  user test yang aktif di minggu 78-84: {test_users.is_in(last7['user_id'].unique().implode()).mean():.3f}")

out("\n=== Profil user (median / mean / share) ===")
out(f"{'':8s} {'users':>7s} {'gap med':>7s} {'gap mean':>8s} {'n med':>6s} {'n7 mean':>7s} {'%beli':>6s} {'%cpend':>7s} {'items med':>9s} {'ndays med':>9s}")
for k, u in prof.items():
    out(f"{k:8s} {u.height:7d} {u['gap'].median():7.1f} {u['gap'].mean():8.2f} {u['n'].median():6.1f} {u['n7'].mean():7.2f} "
        f"{(u['nbuy']>0).mean():6.3f} {(u['cpend']>0).mean():7.3f} {u['nitems'].median():9.1f} {u['ndays'].median():9.1f}")

out("\n=== Komposisi segmen gap (share user) ===")
segs = sorted(prof["test85"]["sg"].unique().to_list())
out(f"{'':10s} " + " ".join(f"{s:>10s}" for s in segs))
for k, u in prof.items():
    vc = u.group_by("sg").len()
    m = dict(zip(vc["sg"], vc["len"]))
    out(f"{k:10s} " + " ".join(f"{m.get(s,0)/u.height:10.3f}" for s in segs))
out("\n=== Komposisi segmen n (share user) ===")
segs_n = sorted(prof["test85"]["sn"].unique().to_list())
for k, u in prof.items():
    vc = u.group_by("sn").len()
    m = dict(zip(vc["sn"], vc["len"]))
    out(f"{k:10s} " + " ".join(f"{s} {m.get(s,0)/u.height:.3f}" for s in segs_n))

# ---------------------------------------------------------------- taksiran recall test v1
out("\n=== Taksiran recall test v1 dari segmen validasi (v1 = phase0_pred) ===")
for c in [71, 78]:
    f = P.CACHE / f"phase0_pred_{c}.parquet"
    if not f.exists():
        continue
    v1 = pl.read_parquet(f, columns=["user_id", "product_id", "pred_rank"]).filter(pl.col("pred_rank") <= 30)
    tv = tvs[c].join(v1.select("user_id", "product_id", pl.lit(1).alias("h")), on=["user_id", "product_id"], how="left").with_columns(pl.col("h").fill_null(0))
    u = prof[f"val{c}"].select("user_id", "sg", "sn")
    per = tv.join(u, on="user_id").group_by("sg", "sn").agg(pl.col("user_id").n_unique().alias("nu"), pl.len().alias("np"), pl.col("h").sum().alias("nh"))
    per = per.with_columns((pl.col("np") / pl.col("nu")).alias("bsize"), (pl.col("nh") / pl.col("np")).alias("rec"))
    tc = prof["test85"].group_by("sg", "sn").len().rename({"len": "nt"})
    j = per.join(tc, on=["sg", "sn"], how="left").with_columns(pl.col("nt").fill_null(0))
    val_rec = per["nh"].sum() / per["np"].sum()
    w = j["nt"] * j["bsize"]
    est = (w * j["rec"]).sum() / w.sum()
    out(f"  cut {c}: recall val {val_rec:.4f} -> taksiran test (komposisi test) {est:.4f}  | basket/user val {per['np'].sum()/per['nu'].sum():.3f}")
    out("    per segmen gap: rec val / share pembelian val / share pembelian test (taksir)")
    g = j.group_by("sg").agg(pl.col("nh").sum(), pl.col("np").sum(), (pl.col("nt") * pl.col("bsize")).sum().alias("wt")).sort("sg")
    for r in g.iter_rows(named=True):
        out(f"    {r['sg']:10s} {r['nh']/r['np']:.3f} / {r['np']/g['np'].sum():.3f} / {r['wt']/g['wt'].sum():.3f}")

(P.OUT_DIR / "bb_shift.txt").write_text(buf.getvalue(), encoding="utf-8")
print("tulis output/bb_shift.txt")
