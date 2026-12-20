"""v8 F0: EDA lanjutan (PLAN_V8.md) -> output/v8_eda_report.txt

python v8_eda.py [E1,E2,E3,E4,E5]
E1 regime shift d76 | E2 konsentrasi & keterdugaan pop | E3 user test vs val
E4 cart -> beli     | E5 horizon transisi item (sentuh -> beli dalam 1-9 hari) vs co-visit same-day
"""
import sys
import time

import numpy as np
import polars as pl

import v2_pipeline as P

SECS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["E1", "E2", "E3", "E4", "E5"]
OUT = P.OUT_DIR / f"v8_eda_{'_'.join(SECS)}.txt"
lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    lines.append(s)


ev, it = P.load()
SALE = (45, 47)
# minggu: blok 7 hari yang berakhir di hari 84 (minggu w = [85-7(k+1), 85-7k))
wk = lambda d: ((84 - d) // 7)

# ======================================================================= E1
if "E1" in SECS:
    say("\n[E1] Regime per minggu (minggu 0 = 18-24 Des, hari 78-84)")
    # per (user, day): hari aktif sebelumnya, jumlah event sebelumnya
    ud = (ev.group_by("user_id", "day").agg(pl.len().alias("n"), pl.col("buy").sum().alias("b"))
            .sort("user_id", "day")
            .with_columns(pl.col("day").shift(1).over("user_id").alias("prev"),
                          (pl.col("n").cum_sum().over("user_id") - pl.col("n")).alias("nprior")))
    first = ev.group_by("user_id", "product_id").agg(pl.col("day").min().alias("fd"))
    b = (ev.filter(pl.col("buy") == 1).select("user_id", "product_id", "day")
           .join(first, on=["user_id", "product_id"]).join(ud.select("user_id", "day", "prev", "nprior"), on=["user_id", "day"])
           .with_columns((pl.col("fd") >= pl.col("day")).alias("explore"),
                         pl.col("prev").is_null().alias("newu"),
                         ((pl.col("day") - pl.col("prev")) > 14).fill_null(False).alias("dorm"),
                         (pl.col("nprior") <= 2).alias("light"),
                         ((84 - pl.col("day").cast(pl.Int32)) // 7).alias("w")))
    act = ud.with_columns(((84 - pl.col("day").cast(pl.Int32)) // 7).alias("w"))
    g = (b.group_by("w").agg(pl.len().alias("buys"), pl.col("user_id").n_unique().alias("buyers"),
                             pl.col("explore").mean().alias("explore"), pl.col("newu").mean().alias("newu_buy"),
                             pl.col("dorm").mean().alias("dorm"), pl.col("light").mean().alias("light"))
           .join(act.group_by("w").agg(pl.col("user_id").n_unique().alias("active"), pl.col("n").sum().alias("events"),
                                       pl.col("prev").is_null().sum().alias("new_users")), on="w").sort("w", descending=True))
    say("    minggu  hari      buys  buyers  active   events  newusr | %explore %userbaru %dorman>14h %ringan<=2ev | buy/user aktif")
    for r in g.iter_rows(named=True):
        lo = 85 - 7 * (r["w"] + 1)
        say(f"    w{r['w']:<3d} {lo:>3d}-{lo+6:<3d} {r['buys']:>7,} {r['buyers']:>7,} {r['active']:>7,} {r['events']:>8,} {r['new_users']:>7,} |"
            f"   {r['explore']:.3f}    {r['newu_buy']:.3f}      {r['dorm']:.3f}        {r['light']:.3f}   | {r['buyers']/r['active']:.3f}")
    say("\n    harian hari 70-84:")
    gd = (b.filter(pl.col("day") >= 70).group_by("day").agg(pl.len().alias("buys"), pl.col("explore").mean().alias("ex"),
                                                            pl.col("dorm").mean().alias("dorm"), pl.col("newu").mean().alias("nu"))
            .join(ud.filter(pl.col("day") >= 70).group_by("day").agg(pl.col("user_id").n_unique().alias("act"),
                                                                     pl.col("prev").is_null().sum().alias("new")), on="day").sort("day"))
    for r in gd.iter_rows(named=True):
        say(f"    hari {r['day']} buys {r['buys']:>6,} aktif {r['act']:>6,} user-baru {r['new']:>6,} | explore {r['ex']:.3f} dorman {r['dorm']:.3f} userbaru-beli {r['nu']:.3f}")

# ======================================================================= E2
if "E2" in SECS:
    say("\n[E2] Konsentrasi & keterdugaan popularitas per minggu")
    say("    minggu | share buy top30/150/1000 (oracle minggu itu) | share ditangkap top150/1000 minggu SEBELUMNYA | top150 3 hari terakhir | overlap top150")
    bw = ev.filter(pl.col("buy") == 1).with_columns(((84 - pl.col("day").cast(pl.Int32)) // 7).alias("w"))
    for w in range(10, -1, -1):
        lo = 85 - 7 * (w + 1)
        cur = bw.filter(pl.col("w") == w).group_by("product_id").len().sort("len", descending=True)
        prv = bw.filter(pl.col("w") == w + 1).group_by("product_id").len().sort("len", descending=True)
        p3 = bw.filter((pl.col("day") >= lo - 3) & (pl.col("day") < lo)).group_by("product_id").len().sort("len", descending=True)
        tot = cur["len"].sum()
        sh = lambda k: cur.head(k)["len"].sum() / tot
        cap = lambda src, k: cur.join(src.head(k).select("product_id"), on="product_id", how="semi")["len"].sum() / tot
        ov = cur.head(150).join(prv.head(150), on="product_id", how="semi").height / 150
        say(f"    w{w:<2d} {lo:>3d}-{lo+6:<3d} | {sh(30):.3f} {sh(150):.3f} {sh(1000):.3f} | {cap(prv, 150):.3f} {cap(prv, 1000):.3f} | {cap(p3, 150):.3f} | {ov:.2f}")

# ======================================================================= E3
if "E3" in SECS:
    say("\n[E3] Profil user test (cut 85) vs pembeli validasi (cut 71/78) vs semua user aktif 28 hari")

    def prof(cut, users, name):
        h = ev.filter(pl.col("day") < cut).join(pl.DataFrame({"user_id": users}), on="user_id", how="semi")
        u = h.group_by("user_id").agg(pl.len().alias("n"), (cut - pl.col("day").max()).alias("age"), pl.col("buy").sum().alias("b"),
                                      pl.col("product_id").n_unique().alias("items"),
                                      ((pl.col("cart") == 1) & (pl.col("day") >= cut - 14)).sum().alias("c14"),
                                      (pl.col("day") >= cut - 7).sum().alias("n7"))
        q = lambda c, v: (u[c] <= v).mean()
        say(f"    {name:26s} user {u.height:>6,} | med ev {u['n'].median():>4.0f} | ev<=2 {q('n', 2):.3f} | age<=3 {q('age', 3):.3f} age<=14 {q('age', 14):.3f}"
            f" age>30 {1-q('age', 30):.3f} | pernah beli {(u['b'] > 0).mean():.3f} | cart14 {(u['c14'] > 0).mean():.3f} | aktif7h {(u['n7'] > 0).mean():.3f}")
        return u

    for cut in (64, 71, 78):
        prof(cut, P.week_target(cut)["user_id"].unique().to_list(), f"pembeli minggu cut {cut}")
    prof(85, P.sub_users().to_list(), "USER TEST cut 85")
    for cut in (78, 85):
        act = ev.filter((pl.col("day") < cut) & (pl.col("day") >= cut - 28))["user_id"].unique().to_list()
        prof(cut, act, f"semua aktif 28h cut {cut}")
    # berapa user test yang aktif di tiap hari terakhir
    su = P.sub_users()
    last = ev.join(pl.DataFrame({"user_id": su}), on="user_id", how="semi").group_by("user_id").agg(pl.col("day").max().alias("ld"))
    say("    user test: hari aktif terakhir 78..84 -> " + " ".join(f"{d}:{(last['ld'] == d).mean():.3f}" for d in range(78, 85)))
    for cut in (71, 78):
        tu = P.week_target(cut)["user_id"].unique()
        l2 = ev.filter(pl.col("day") < cut).join(pl.DataFrame({"user_id": tu}), on="user_id", how="semi").group_by("user_id").agg(pl.col("day").max().alias("ld"))
        say(f"    pembeli cut {cut}: hari aktif terakhir {cut-7}..{cut-1} -> " + " ".join(f"{d}:{(l2['ld'] == d).mean():.3f}" for d in range(cut - 7, cut)))

# ======================================================================= E4
if "E4" in SECS:
    say("\n[E4] Cart -> beli")
    c = ev.filter(pl.col("cart") == 1).group_by("user_id", "product_id").agg(pl.col("day").alias("cd"))
    bb = ev.filter(pl.col("buy") == 1).group_by("user_id", "product_id").agg(pl.col("day").alias("bd"))
    # lag: untuk tiap hari cart, beli pertama pada hari >= cart
    cx = (ev.filter(pl.col("cart") == 1).select("user_id", "product_id", pl.col("day").alias("cday"))
            .join(ev.filter(pl.col("buy") == 1).select("user_id", "product_id", pl.col("day").alias("bday")), on=["user_id", "product_id"], how="left")
            .filter(pl.col("bday").is_null() | (pl.col("bday") >= pl.col("cday")))
            .group_by("user_id", "product_id", "cday").agg(pl.col("bday").min()))
    cx = cx.with_columns((pl.col("bday") - pl.col("cday")).alias("lag"), ((84 - pl.col("cday").cast(pl.Int32)) // 7).alias("w"))
    say("    minggu cart | n cart | beli hari sama | beli 1-7 hari | 8+ hari | tidak beli")
    for w in range(11, 0, -1):
        x = cx.filter(pl.col("w") == w); m = max(x.height, 1)
        say(f"    w{w:<3d}       {x.height:>7,} | {(x['lag'] == 0).sum()/m:.3f} | {x['lag'].is_between(1, 7).sum()/m:.3f} | {(x['lag'] >= 8).sum()/m:.3f} | {x['lag'].is_null().sum()/m:.3f}")
    say("    P(beli di [cut,cut+7) | cart pending, umur cart) per cut:")
    for cut in (64, 71, 78):
        h = ev.filter(pl.col("day") < cut)
        lastc = h.filter(pl.col("cart") == 1).group_by("user_id", "product_id").agg(pl.col("day").max().alias("lc"))
        lastb = h.filter(pl.col("buy") == 1).group_by("user_id", "product_id").agg(pl.col("day").max().alias("lb"))
        pend = lastc.join(lastb, on=["user_id", "product_id"], how="left").filter(pl.col("lb").is_null() | (pl.col("lb") < pl.col("lc")))
        tv = P.week_target(cut).with_columns(pl.lit(1).alias("y"))
        pend = pend.join(tv, on=["user_id", "product_id"], how="left").with_columns(pl.col("y").fill_null(0), (cut - pl.col("lc")).alias("age"))
        parts = []
        for lo, hi in ((1, 1), (2, 3), (4, 7), (8, 14), (15, 30), (31, 99)):
            x = pend.filter(pl.col("age").is_between(lo, hi))
            parts.append(f"{lo}-{hi}h {x['y'].mean():.3f}(n{x.height:,})")
        say(f"    cut {cut}: " + " | ".join(parts) + f" | porsi target dari cart pending {pend['y'].sum()/tv.height:.3f}")

# ======================================================================= E5
if "E5" in SECS:
    say("\n[E5] Transisi item horizon minggu vs co-visit same-day, sebagai sumber explore (cut 78 & 71)")
    for cut in (71, 78):
        t0 = time.time()
        h = ev.filter((pl.col("day") < cut) & (pl.col("day") >= cut - 56) & ~pl.col("day").is_between(*SALE))
        touch = h.select("user_id", "product_id", "day").unique()
        firstt = touch.group_by("user_id", "product_id").agg(pl.col("day").min().alias("ft"))
        buys = (h.filter(pl.col("buy") == 1).select("user_id", pl.col("product_id").alias("j"), pl.col("day").alias("bd")).unique()
                  .join(firstt.rename({"product_id": "j", "ft": "ftj"}), on=["user_id", "j"]))
        # T7: sentuh i di hari d, beli j di hari bd, 1 <= bd-d <= 9, j belum disentuh sebelum d (explore dari sudut pandang hari d)
        # batasi: per (user, bd) ambil 30 item sentuhan terbaru sebelum bd
        tch = touch.rename({"product_id": "i", "day": "d"})
        pr = (buys.join(tch, on="user_id").filter(((pl.col("bd") - pl.col("d")).is_between(1, 9)) & (pl.col("i") != pl.col("j")) & (pl.col("ftj") >= pl.col("d")))
                  .group_by("user_id", "j", "i").agg(pl.lit(1).alias("o")))
        T7 = pr.group_by("i", "j").agg(pl.len().alias("c"))
        degi = tch.group_by("i").agg(pl.col("user_id").n_unique().alias("ni"))
        T7 = T7.join(degi, on="i").with_columns((pl.col("c") / (pl.col("ni") + 10)).alias("p")).filter(pl.col("c") >= 2)
        # CV: same-day co-visit (user-hari), maks 30 item per user-hari
        td = touch.with_columns(pl.col("product_id").rank("ordinal").over("user_id", "day").alias("rr")).filter(pl.col("rr") <= 30).drop("rr")
        cv = (td.join(td, on=["user_id", "day"]).filter(pl.col("product_id") != pl.col("product_id_right"))
                .group_by("product_id", "product_id_right").agg(pl.col("user_id").n_unique().alias("c"))
                .rename({"product_id": "i", "product_id_right": "j"}).filter(pl.col("c") >= 2)
                .join(degi, on="i").with_columns((pl.col("c") / (pl.col("ni") + 10)).alias("p")))
        say(f"  cut {cut}: pasangan T7 {T7.height:,} | CV {cv.height:,} [{time.time()-t0:.0f}s]")
        # pemicu user: item disentuh di 7 hari terakhir, bobot 1/(1+umur)
        tu = P.week_target(cut)["user_id"].unique()
        full = ev.filter(pl.col("day") < cut).join(pl.DataFrame({"user_id": tu}), on="user_id", how="semi")
        seen = full.select("user_id", "product_id").unique()
        trig = (full.filter(pl.col("day") >= cut - 7).group_by("user_id", "product_id").agg(pl.col("day").max().alias("ld"))
                    .with_columns((1.0 / (1 + cut - 1 - pl.col("ld"))).alias("wt")).rename({"product_id": "i"}))
        tv = P.week_target(cut).select("user_id", "product_id")
        tex = tv.join(seen, on=["user_id", "product_id"], how="anti")
        n = tv.height
        cand = pl.read_parquet(P.CACHE / f"v4_tgt_{cut}.parquet", columns=["user_id", "product_id"])
        newex = tex.join(cand, on=["user_id", "product_id"], how="anti")
        say(f"  explore target {tex.height/n:.3f} dari total | explore di luar kandidat v4 {newex.height/n:.3f}")
        for name, M in (("T7 (sentuh->beli 1-9h)", T7), ("CV same-day", cv)):
            sc = (trig.join(M.select("i", "j", "p"), on="i").group_by("user_id", "j").agg((pl.col("wt") * pl.col("p")).sum().alias("s"))
                      .rename({"j": "product_id"}).join(seen, on=["user_id", "product_id"], how="anti")
                      .with_columns(pl.col("s").rank("ordinal", descending=True).over("user_id").alias("rk")))
            parts = []
            for K in (20, 50, 100, 200):
                top = sc.filter(pl.col("rk") <= K).select("user_id", "product_id")
                parts.append(f"@{K} explore {tex.join(top, on=['user_id', 'product_id'], how='semi').height/n:.4f}"
                             f" (baru di luar kandidat v4 {newex.join(top, on=['user_id', 'product_id'], how='semi').height/n:.4f})")
            say(f"    {name:24s} " + " | ".join(parts))

OUT.write_text("\n".join(lines), encoding="utf-8")
print("Tersimpan", OUT)
