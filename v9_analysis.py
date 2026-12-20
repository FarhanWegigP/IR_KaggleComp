"""v9: analisa mendalam FINAL6 vs model lain (cut 71 & 78) -> output/v9_analysis.txt

[1] recall per segmen: FINAL3, FINAL4, FINAL6, c1ens, w1ens, v1, f2c
[2] posisi rank positif yang terlewat di FINAL6 (near-miss 31-40 dst)
[3] komplementaritas: oracle union, model yang paling banyak "menyelamatkan" miss FINAL6
[4] pasca-proses: geser skor repeat (+delta), batasi item super-populer, kuota repeat per user
[5] konsentrasi item: berapa user yang dapat item yang sama vs berapa yang benar-benar beli
"""
import numpy as np
import polars as pl

import v2_pipeline as P
import v4_lib as L

OUT = P.OUT_DIR / "v9_analysis.txt"
lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); lines.append(s)


S = lambda c, n, col="s", w=1: (P.CACHE / f"{n}_{c}.parquet", col, w)
ev, _ = P.load()


def blends(cut):
    ens = L.rrf([S(cut, f"v6p_{m}") for m in ("h11", "g12", "g5", "g4a")], k=20)
    c1 = pl.read_parquet(P.CACHE / f"v8p_c1ens_{cut}.parquet"); w1 = pl.read_parquet(P.CACHE / f"v8p_w1ens_{cut}.parquet")
    old = [S(cut, "phase0_pred", "s_lgb", 3), S(cut, "v4p_e1_xgbbin"), S(cut, "v4p_e1_xgb"), S(cut, "v4p_e3_xgbbin"), S(cut, "v4p_e3_xgb"), S(cut, "v4p_e5_lgbnn")]
    f3 = old + [S(cut, "v4p_h1_xgbbin", w=2), S(cut, "v4p_h1_xgb", w=2), (ens, "s", 2)]
    f4 = old + [(ens, "s", 2), S(cut, "v4p_v8f2c_xgbbin", w=2), S(cut, "v4p_h1_xgb", w=2), S(cut, "v8p_mens", w=8)]
    f6 = f4 + [(c1, "s", 16), (w1, "s", 16)]
    return {"FINAL3": L.rrf(f3, k=20), "FINAL4": L.rrf(f4, k=20), "FINAL6": L.rrf(f6, k=20),
            "c1ens": c1, "w1ens": w1, "v1": pl.read_parquet(P.CACHE / f"phase0_pred_{cut}.parquet", columns=["user_id", "product_id", "s_lgb"]).rename({"s_lgb": "s"}),
            "f2c": pl.read_parquet(P.CACHE / f"v4p_v8f2c_xgbbin_{cut}.parquet"), "nwb_ens": ens}


def ranked(sc):
    return sc.with_columns(pl.col("s").rank("ordinal", descending=True).over("user_id").alias("rk"))


for cut in (71, 78):
    say(f"\n{'=' * 100}\nCUT {cut}\n{'=' * 100}")
    hist = ev.filter(pl.col("day") < cut)
    tv = P.week_target(cut).select("user_id", "product_id"); n = tv.height
    seen = hist.select("user_id", "product_id").unique().with_columns(pl.lit(1, pl.Int8).alias("rep"))
    u = hist.group_by("user_id").agg(pl.len().alias("u_ev"), (cut - pl.col("day").max()).alias("u_age"))
    tday = (ev.filter((pl.col("day") >= cut) & (pl.col("day") < cut + 7) & (pl.col("buy") == 1))
              .group_by("user_id", "product_id").agg((pl.col("day").min() - cut).alias("tday")))
    ib7 = (hist.filter((pl.col("day") >= cut - 7) & (pl.col("buy") == 1)).group_by("product_id").len()
               .with_columns(pl.col("len").rank("ordinal", descending=True).alias("poprk")).select("product_id", "poprk"))
    d = (tv.join(seen, on=["user_id", "product_id"], how="left").with_columns(pl.col("rep").fill_null(0))
           .join(u, on="user_id", how="left").join(tday, on=["user_id", "product_id"], how="left").join(ib7, on="product_id", how="left")
           .with_columns(
               pl.when(pl.col("u_age") <= 3).then(pl.lit("a0-3")).when(pl.col("u_age") <= 14).then(pl.lit("a4-14"))
                 .when(pl.col("u_age") <= 30).then(pl.lit("a15-30")).otherwise(pl.lit("a31+")).alias("seg_age"),
               pl.when(pl.col("u_ev") <= 2).then(pl.lit("e1-2")).when(pl.col("u_ev") <= 7).then(pl.lit("e3-7"))
                 .when(pl.col("u_ev") <= 30).then(pl.lit("e8-30")).otherwise(pl.lit("e31+")).alias("seg_ev"),
               pl.when(pl.col("tday") <= 1).then(pl.lit("d0-1")).when(pl.col("tday") <= 4).then(pl.lit("d2-4")).otherwise(pl.lit("d5-6")).alias("seg_day"),
               pl.when(pl.col("poprk") <= 150).then(pl.lit("p<=150")).when(pl.col("poprk") <= 1000).then(pl.lit("p151-1k"))
                 .when(pl.col("poprk").is_not_null()).then(pl.lit("p>1k")).otherwise(pl.lit("p0")).alias("seg_pop")))
    B = {k: ranked(v) for k, v in blends(cut).items()}
    for k, r in B.items():
        d = d.join(r.select("user_id", "product_id", pl.col("rk").alias(f"rk_{k}")), on=["user_id", "product_id"], how="left")
        d = d.with_columns((pl.col(f"rk_{k}") <= 30).fill_null(False).alias(k))
    names = list(B)

    say("\n[1] Recall per segmen (porsi baris pertama)")
    segs = ["seg_age", "seg_ev", "seg_day", "seg_pop"]
    vals = {s: sorted(d[s].unique().to_list()) for s in segs}
    say(f"    {'model':8s} {'total':>6s} {'rep':>6s} {'exp':>6s} | " + " ".join(f"{v:>7s}" for s in segs for v in vals[s]))
    say(f"    {'porsi':8s} {'':>6s} {d['rep'].mean():6.3f} {1-d['rep'].mean():6.3f} | " + " ".join(f"{(d[s] == v).mean():7.3f}" for s in segs for v in vals[s]))
    for k in names:
        say(f"    {k:8s} {d[k].mean():6.4f} {d.filter(pl.col('rep') == 1)[k].sum()/n:6.4f} {d.filter(pl.col('rep') == 0)[k].sum()/n:6.4f} | "
            + " ".join(f"{d.filter(pl.col(s) == v)[k].mean():7.3f}" for s in segs for v in vals[s]))

    say("\n[2] Posisi rank positif di FINAL6 (porsi total pembelian)")
    rk = d["rk_FINAL6"]
    for lo, hi in ((1, 10), (11, 20), (21, 30), (31, 35), (36, 40), (41, 50), (51, 100), (101, 300)):
        x = d.filter(rk.is_between(lo, hi))
        say(f"    rank {lo:>3d}-{hi:<3d}: {x.height/n:.4f} (repeat {x['rep'].mean() if x.height else 0:.2f})")
    say(f"    tidak di top-300 blend: {rk.is_null().mean():.4f} (repeat {d.filter(rk.is_null())['rep'].mean():.2f})")

    say("\n[3] Komplementaritas terhadap FINAL6")
    others = [k for k in names if k != "FINAL6"]
    un = d.select(pl.any_horizontal([pl.col(k) for k in names]))[:, 0]
    say(f"    oracle union {un.mean():.4f} | FINAL6 {d['FINAL6'].mean():.4f}")
    for k in others:
        a = d.filter(pl.col(k) & ~pl.col("FINAL6")).height / n; b = d.filter(~pl.col(k) & pl.col("FINAL6")).height / n
        say(f"    {k:8s} kena & F6 miss {a:.4f} | miss & F6 kena {b:.4f} | net {a-b:+.4f}")

    say("\n[4] Pasca-proses FINAL6")
    f6 = B["FINAL6"].join(seen, on=["user_id", "product_id"], how="left").with_columns(pl.col("rep").fill_null(0))

    def rec(sc):
        top = sc.sort(["s2", "product_id"], descending=[True, False]).group_by("user_id", maintain_order=True).head(30)
        return tv.join(top, on=["user_id", "product_id"], how="semi").height / n
    base = rec(f6.with_columns(pl.col("s").alias("s2")))
    say(f"    dasar {base:.4f}")
    # (a) geser skor repeat: s2 = s * (1 + delta) untuk repeat (RRF skor >0)
    for dl in (-0.1, 0.05, 0.1, 0.2, 0.4):
        say(f"    (a) repeat x(1{dl:+.2f}): {rec(f6.with_columns((pl.col('s') * pl.when(pl.col('rep') == 1).then(1 + dl).otherwise(1.0)).alias('s2'))) - base:+.4f}")
    # (b) item super-populer: penalti item yang direkomendasikan ke > X% user
    cnt = f6.filter(pl.col("rk") <= 30).group_by("product_id").len().rename({"len": "nrec"})
    nu = f6["user_id"].n_unique()
    g = f6.join(cnt, on="product_id", how="left").with_columns(pl.col("nrec").fill_null(0))
    for frac, pen in ((0.2, 0.9), (0.3, 0.9), (0.3, 0.8), (0.5, 0.9)):
        say(f"    (b) item di top30 >{frac:.0%} user x{pen}: {rec(g.with_columns((pl.col('s') * pl.when(pl.col('nrec') > frac * nu).then(pen).otherwise(1.0)).alias('s2'))) - base:+.4f}")

    say("\n[5] Konsentrasi: item paling sering direkomendasikan di top30 FINAL6 vs pembelian nyata")
    tb = tv.group_by("product_id").len().rename({"len": "nbuy"})
    top_items = cnt.sort("nrec", descending=True).head(10).join(tb, on="product_id", how="left").with_columns(pl.col("nbuy").fill_null(0))
    for r in top_items.iter_rows(named=True):
        say(f"    item {r['product_id']:>6d}: direkomendasikan ke {r['nrec']/nu:.1%} user | dibeli {r['nbuy']} kali (presisi {r['nbuy']/r['nrec']:.4f})")
    slots_top = cnt.filter(pl.col("nrec") > 0.1 * nu)["nrec"].sum() / (nu * 30)
    say(f"    porsi slot yang dipakai item 'ke >10% user': {slots_top:.3f}")

OUT.write_text("\n".join(lines), encoding="utf-8")
print("Tersimpan", OUT)
