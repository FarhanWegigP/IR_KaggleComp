"""v7_cmp: evaluasi perbandingan SEMUA model di cut 71 & 78 -> output/v7_cmp_report.txt

Untuk tiap model: recall total / repeat / explore, recall per segmen.
Lalu komplementaritas terhadap model terbaik (BEST): pasangan yang dikena model lain tapi
dilewatkan BEST, dan ciri-cirinya (repeat/explore, segmen, rank BEST, pop item, jalur covis).
"""
import polars as pl

import v2_pipeline as P
import v4_lib as L

BEST = "h1_xgbbin"
OUT = P.OUT_DIR / "v7_cmp_report.txt"
lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    lines.append(s)


def src(cut):
    c = lambda n, col="s": (P.CACHE / f"{n}_{cut}.parquet", col)
    m = {
        "v1_lgb": c("phase0_pred", "s_lgb"),
        "e1_xgbbin": c("v4p_e1_xgbbin"), "e1_xgb": c("v4p_e1_xgb"), "e1_nosas": c("v4p_e1nosas_xgbbin"),
        "e3_xgbbin": c("v4p_e3_xgbbin"), "e3_xgb": c("v4p_e3_xgb"), "e5_lgbnn": c("v4p_e5_lgbnn"),
        "e4m_explore": c("v4p_e4m"), "h0_xgbbin": c("v4p_h0_xgbbin"),
        "h1_xgbbin": c("v4p_h1_xgbbin"), "h1_xgb": c("v4p_h1_xgb"),
        "nwb_h11": c("v6p_h11"), "nwb_g12": c("v6p_g12"), "nwb_g5": c("v6p_g5"), "nwb_g4a": c("v6p_g4a"),
    }
    return m


def top30(path_or_df, col):
    x = pl.read_parquet(path_or_df, columns=["user_id", "product_id", col]) if not isinstance(path_or_df, pl.DataFrame) else path_or_df
    return (x.sort([col, "product_id"], descending=[True, False]).group_by("user_id", maintain_order=True).head(30)
              .select("user_id", "product_id"))


ev, it = P.load()
for cut in (71, 78):
    say(f"\n{'=' * 100}\nCUT {cut}\n{'=' * 100}")
    hist = ev.filter(pl.col("day") < cut)
    tv = P.week_target(cut).select("user_id", "product_id")
    n = tv.height
    seen = hist.select("user_id", "product_id").unique().with_columns(pl.lit(1, pl.Int8).alias("rep"))
    u = hist.group_by("user_id").agg(pl.len().alias("u_ev"), (cut - pl.col("day").max()).alias("u_age"), pl.col("buy").sum().alias("u_buys"))
    tday = (ev.filter((pl.col("day") >= cut) & (pl.col("day") < cut + 7) & (pl.col("buy") == 1))
              .group_by("user_id", "product_id").agg((pl.col("day").min() - cut).alias("tday")))
    ib7 = (hist.filter((pl.col("day") >= cut - 7) & (pl.col("buy") == 1)).group_by("product_id").len()
               .with_columns(pl.col("len").rank("ordinal", descending=True).alias("poprk")).select("product_id", "poprk"))
    d = (tv.join(seen, on=["user_id", "product_id"], how="left").with_columns(pl.col("rep").fill_null(0))
           .join(u, on="user_id", how="left").join(tday, on=["user_id", "product_id"], how="left")
           .join(ib7, on="product_id", how="left")
           .with_columns(
               pl.when(pl.col("u_age") <= 3).then(pl.lit("age0-3")).when(pl.col("u_age") <= 14).then(pl.lit("age4-14"))
                 .when(pl.col("u_age") <= 30).then(pl.lit("age15-30")).otherwise(pl.lit("age31+")).alias("seg_age"),
               pl.when(pl.col("u_ev") <= 2).then(pl.lit("ev1-2")).when(pl.col("u_ev") <= 7).then(pl.lit("ev3-7"))
                 .when(pl.col("u_ev") <= 30).then(pl.lit("ev8-30")).otherwise(pl.lit("ev31+")).alias("seg_ev"),
               pl.when(pl.col("tday") <= 1).then(pl.lit("d0-1")).when(pl.col("tday") <= 4).then(pl.lit("d2-4")).otherwise(pl.lit("d5-6")).alias("seg_day"),
               pl.when(pl.col("poprk") <= 150).then(pl.lit("pop<=150")).when(pl.col("poprk") <= 1000).then(pl.lit("pop151-1k"))
                 .when(pl.col("poprk").is_not_null()).then(pl.lit("pop>1k")).otherwise(pl.lit("pop0")).alias("seg_pop")))
    S = src(cut)
    # ensemble NWB & FINAL3 blend (dibangun di sini)
    nwb_ens = L.rrf([(p, c, 1) for k, (p, c) in S.items() if k.startswith("nwb_")], k=20)
    old = [S["v1_lgb"] + (3,)] + [S[k] + (1,) for k in ("e1_xgbbin", "e1_xgb", "e3_xgbbin", "e3_xgb", "e5_lgbnn")]
    final3 = L.rrf(old + [S["h1_xgbbin"] + (2,), S["h1_xgb"] + (2,), (nwb_ens, "s", 2)], k=20)
    tops = {k: top30(p, c) for k, (p, c) in S.items()}
    tops["nwb_ens"] = top30(nwb_ens, "s")
    tops["FINAL3"] = top30(final3, "s")
    for k, t in tops.items():
        d = d.join(t.with_columns(pl.lit(True).alias(k)), on=["user_id", "product_id"], how="left").with_columns(pl.col(k).fill_null(False))
    names = list(tops)

    say("\n[1] Recall per model (total | repeat | explore) dan per segmen (recall di dalam segmen)")
    segs = ["seg_age", "seg_ev", "seg_day", "seg_pop"]
    vals = {s: sorted(d[s].unique().to_list()) for s in segs}
    hdr = "  ".join(f"{v:>9s}" for s in segs for v in vals[s])
    say(f"    {'model':13s} {'total':>6s} {'rep':>6s} {'exp':>6s} | {hdr}")
    say(f"    {'(porsi)':13s} {'':>6s} {d['rep'].mean():6.3f} {1-d['rep'].mean():6.3f} | " +
        "  ".join(f"{(d[s] == v).mean():9.3f}" for s in segs for v in vals[s]))
    for k in names:
        tot = d[k].mean(); rp = d.filter(pl.col("rep") == 1)[k].sum() / n; ex = d.filter(pl.col("rep") == 0)[k].sum() / n
        segv = "  ".join(f"{d.filter(pl.col(s) == v)[k].mean():9.3f}" for s in segs for v in vals[s])
        say(f"    {k:13s} {tot:6.4f} {rp:6.4f} {ex:6.4f} | {segv}")

    say(f"\n[2] Komplementaritas vs BEST={BEST} (BEST recall {d[BEST].mean():.4f})")
    union = d.select(pl.any_horizontal([pl.col(k) for k in names if k != "FINAL3"]))[:, 0]
    say(f"    oracle union semua model (kena di salah satu top30): {union.mean():.4f}  <- batas atas blend")
    say(f"    {'model':13s} {'+kena,BEST miss':>15s} {'-miss,BEST kena':>15s} {'net':>8s} {'+rep':>6s} {'+exp':>6s}")
    for k in names:
        if k == BEST:
            continue
        a = d.filter(pl.col(k) & ~pl.col(BEST)); b = d.filter(~pl.col(k) & pl.col(BEST))
        say(f"    {k:13s} {a.height/n:15.4f} {b.height/n:15.4f} {(a.height-b.height)/n:+8.4f} {a['rep'].sum()/n:6.4f} {(a.height-a['rep'].sum())/n:6.4f}")

    # rank BEST untuk pasangan yang dikena model lain tapi BEST miss
    br = (pl.read_parquet(S[BEST][0]).with_columns(pl.col("s").rank("ordinal", descending=True).over("user_id").alias("brk"))
            .select("user_id", "product_id", "brk"))
    others = [k for k in names if k not in (BEST, "FINAL3")]
    gain = d.filter(~pl.col(BEST) & pl.any_horizontal([pl.col(k) for k in others])).join(br, on=["user_id", "product_id"], how="left")
    gm = gain.height
    say(f"\n[3] Pasangan yang BEST miss tapi model lain kena: {gm:,} ({gm/n:.4f})")
    say(f"    rank di BEST: 31-60 {((gain['brk'] > 30) & (gain['brk'] <= 60)).sum()/gm:.3f} | 61-150 {((gain['brk'] > 60) & (gain['brk'] <= 150)).sum()/gm:.3f}"
        f" | >150 {(gain['brk'] > 150).sum()/gm:.3f} | bukan kandidat BEST {gain['brk'].is_null().mean():.3f}")
    say(f"    repeat {gain['rep'].mean():.3f} | " + " | ".join(f"{v} {(gain[s] == v).mean():.3f}" for s in ("seg_age", "seg_pop") for v in vals[s]))
    say("    model yang paling sering menyelamatkan (tunggal saja yang kena):")
    for k in others:
        solo = gain.filter(pl.col(k) & ~pl.any_horizontal([pl.col(o) for o in others if o != k]))
        say(f"      {k:13s} kena {gain[k].sum()/n:.4f} | satu-satunya {solo.height/n:.4f}")

    say("\n[4] FINAL3 vs BEST per segmen (selisih recall dalam segmen)")
    for s in segs:
        say("    " + " | ".join(f"{v} {d.filter(pl.col(s) == v)['FINAL3'].mean() - d.filter(pl.col(s) == v)[BEST].mean():+.4f}" for v in vals[s]))

OUT.write_text("\n".join(lines), encoding="utf-8")
print("Tersimpan", OUT)
