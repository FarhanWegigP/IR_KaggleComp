"""v7_eval: evaluasi mendalam model terbaik (2 tahap GBDT) di cut 71 dan 78.

python v7_eval.py [pred_name=v4p_h1_xgbbin]  -> output/v7_eval_report.txt

Membedah setiap pasangan (user, item) yang dibeli di minggu target:
  status: hit / di kandidat rank 31-100 / rank >100 / tidak di kandidat, dipisah repeat vs explore,
  segmen user (jumlah beli di minggu target, aktivitas, umur), alokasi slot, presisi per posisi rank,
  hubungan item yang gagal dengan riwayat user (kategori/brand/pop/baru), hari beli di dalam minggu.
"""
import sys

import numpy as np
import polars as pl

import v2_pipeline as P

PRED = sys.argv[1] if len(sys.argv) > 1 else "v4p_h1_xgbbin"
OUT = P.OUT_DIR / "v7_eval_report.txt"
lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    lines.append(s)


ev, it = P.load()
it_cat = it.select("product_id", pl.when(pl.col("cat") == ">>").then(pl.lit("")).otherwise(pl.col("cat")).alias("cat"), "brand")


def bucket(col, edges, labels):
    e = pl.when(pl.col(col) <= edges[0]).then(pl.lit(labels[0]))
    for b, l in zip(edges[1:], labels[1:-1]):
        e = e.when(pl.col(col) <= b).then(pl.lit(l))
    return e.otherwise(pl.lit(labels[-1]))


def seg_table(df, col, n, title):
    g = (df.group_by(col).agg(pl.len().alias("pairs"), pl.col("hit").sum().alias("hit"),
                              (pl.col("st") == "c31_100").sum().alias("r31"),
                              (pl.col("st") == "nocand").sum().alias("nocand"),
                              (pl.col("rep") == 0).mean().alias("expfrac"),
                              pl.col("user_id").n_unique().alias("users"))
           .sort(col))
    say(f"\n  [{title}]  kolom: porsi penyebut | recall | %rank31-100 | %tidak-di-kandidat | %explore | jml user")
    for r in g.iter_rows(named=True):
        say(f"    {str(r[col]):>12s}  porsi {r['pairs']/n:.3f} | recall {r['hit']/r['pairs']:.3f} | r31-100 {r['r31']/r['pairs']:.3f}"
            f" | nocand {r['nocand']/r['pairs']:.3f} | explore {r['expfrac']:.2f} | {r['users']:,}")


for cut in (71, 78):
    say(f"\n{'=' * 90}\nCUT {cut}  (prediksi: {PRED})\n{'=' * 90}")
    hist = ev.filter(pl.col("day") < cut)
    tv = P.week_target(cut).select("user_id", "product_id")
    tday = (ev.filter((pl.col("day") >= cut) & (pl.col("day") < cut + 7) & (pl.col("buy") == 1))
              .group_by("user_id", "product_id").agg((pl.col("day").min() - cut).alias("tday")))
    n = tv.height
    pr = (pl.read_parquet(P.CACHE / f"{PRED}_{cut}.parquet")
            .with_columns(pl.col("s").rank("ordinal", descending=True).over("user_id").alias("rk")))
    seen = hist.group_by("user_id", "product_id").agg(pl.col("day").max().alias("last_ui"))
    d = (tv.join(pr.select("user_id", "product_id", "rk"), on=["user_id", "product_id"], how="left")
           .join(seen, on=["user_id", "product_id"], how="left")
           .join(tday, on=["user_id", "product_id"], how="left")
           .with_columns(pl.col("last_ui").is_not_null().cast(pl.Int8).alias("rep"),
                         (pl.col("rk") <= 30).fill_null(False).alias("hit"))
           .with_columns(pl.when(pl.col("rk") <= 30).then(pl.lit("hit"))
                         .when(pl.col("rk") <= 100).then(pl.lit("c31_100"))
                         .when(pl.col("rk").is_not_null()).then(pl.lit("c100plus"))
                         .otherwise(pl.lit("nocand")).alias("st")))
    say(f"pasangan target {n:,} | user {tv['user_id'].n_unique():,} | recall@30 {d['hit'].sum()/n:.4f}")

    # ---------------- A. dekomposisi
    say("\n[A] Dekomposisi (porsi dari total pembelian)")
    g = d.group_by("rep", "st").len().sort("rep", "st")
    for r in g.iter_rows(named=True):
        say(f"    {'repeat ' if r['rep'] else 'explore'} {r['st']:>9s}: {r['len']/n:.4f}")

    # ---------------- B. segmen user
    u = (hist.group_by("user_id").agg(pl.len().alias("u_ev"), (cut - pl.col("day").max()).alias("u_age"),
                                      pl.col("buy").sum().alias("u_buys"), pl.col("product_id").n_unique().alias("u_items"),
                                      pl.col("day").n_unique().alias("u_days")))
    ub = tv.group_by("user_id").len().rename({"len": "n_tgt"})
    d = d.join(u, on="user_id", how="left").join(ub, on="user_id", how="left")
    d = d.with_columns(
        bucket("n_tgt", [1, 2, 4, 9], ["a:1", "b:2", "c:3-4", "d:5-9", "e:10+"]).alias("seg_ntgt"),
        bucket("u_ev", [2, 7, 20, 50, 150], ["a:1-2", "b:3-7", "c:8-20", "d:21-50", "e:51-150", "f:150+"]).alias("seg_ev"),
        bucket("u_age", [1, 3, 7, 14, 30], ["a:1", "b:2-3", "c:4-7", "d:8-14", "e:15-30", "f:31+"]).alias("seg_age"),
        bucket("u_buys", [0, 1, 4], ["a:0", "b:1", "c:2-4", "d:5+"]).alias("seg_buys"),
    )
    say("\n[B] Segmen")
    seg_table(d, "seg_ntgt", n, "jumlah item dibeli user di minggu target (bobot micro-recall)")
    seg_table(d, "seg_ev", n, "jumlah event riwayat user")
    seg_table(d, "seg_age", n, "hari sejak event terakhir user")
    seg_table(d, "seg_buys", n, "jumlah beli di riwayat")
    seg_table(d.with_columns(pl.col("tday").cast(pl.Utf8)), "tday", n, "hari ke-berapa di minggu target item dibeli")

    # ---------------- C. alokasi slot & presisi per posisi
    say("\n[C] Presisi per posisi rank (repeat vs explore), di semua user buyer")
    pos = pl.concat([tv.with_columns(pl.lit(1).alias("y"))])
    top = (pr.filter(pl.col("rk") <= 100).join(pos, on=["user_id", "product_id"], how="left")
             .join(seen.select("user_id", "product_id", pl.lit(1).alias("rp")), on=["user_id", "product_id"], how="left")
             .with_columns(pl.col("y").fill_null(0), pl.col("rp").fill_null(0)))
    top = top.with_columns(bucket("rk", [1, 3, 10, 20, 30, 40, 60, 100], ["01", "02-03", "04-10", "11-20", "21-30", "31-40", "41-60", "61-100", "x"]).alias("rb"))
    g = (top.group_by("rb", "rp").agg(pl.len().alias("slots"), pl.col("y").mean().alias("prec"), pl.col("y").sum().alias("hits"))
            .sort("rb", "rp"))
    for r in g.iter_rows(named=True):
        say(f"    rank {r['rb']:>7s} {'repeat ' if r['rp'] else 'explore'}: slot {r['slots']:>9,} | presisi {r['prec']:.4f} | hit {r['hits']:,}")
    t30 = top.filter(pl.col("rk") <= 30).group_by("user_id").agg(pl.col("rp").sum().alias("rep_slots"))
    rep_avail = seen.group_by("user_id").len().rename({"len": "rep_avail"})
    t30 = t30.join(rep_avail, on="user_id", how="left")
    say(f"    rata-rata slot repeat di top30: {t30['rep_slots'].mean():.2f} | item riwayat tersedia median {t30['rep_avail'].median():.0f}")
    # repeat yang tidak masuk top30 tapi dibeli: berapa?
    # ---------------- D. explore yang tidak di kandidat: hubungannya dengan riwayat
    say("\n[D] Explore yang TIDAK di kandidat: hubungan item dengan riwayat user / pasar")
    nc = d.filter((pl.col("rep") == 0) & (pl.col("st") == "nocand")).select("user_id", "product_id")
    ex_all = d.filter(pl.col("rep") == 0).select("user_id", "product_id", "hit")
    h7 = hist.filter(pl.col("day") >= cut - 7)
    ucat = hist.join(it_cat, on="product_id").filter(pl.col("cat") != "").select("user_id", "cat").unique()
    ucat7 = h7.join(it_cat, on="product_id").filter(pl.col("cat") != "").select("user_id", "cat").unique()
    ubr = hist.join(it_cat, on="product_id").filter(pl.col("brand").is_not_null()).select("user_id", "brand").unique()
    ibuy7 = h7.filter(pl.col("buy") == 1).group_by("product_id").len().rename({"len": "b7"})
    iall = hist.group_by("product_id").agg(pl.col("buy").sum().alias("ball"), pl.col("day").min().alias("first"), pl.len().alias("nall"))
    for name, x in (("explore TIDAK di kandidat", nc), ("explore semua", ex_all.select("user_id", "product_id"))):
        x = x.join(it_cat, on="product_id", how="left").join(ibuy7, on="product_id", how="left").join(iall, on="product_id", how="left")
        m = x.height
        f = lambda e: x.filter(e).height / m
        say(f"  {name}: {m:,} pasangan ({m/n:.3f} dari total)")
        say(f"    item belum pernah muncul sebelum cut     {f(pl.col('nall').is_null()):.3f}")
        say(f"    item baru (muncul pertama <7 hari)       {f(pl.col('first') >= cut - 7):.3f}")
        say(f"    item belum pernah dibeli siapa pun        {f(pl.col('ball').fill_null(0) == 0):.3f}")
        say(f"    item tanpa beli 7 hari terakhir           {f(pl.col('b7').is_null()):.3f}")
        say(f"    kategori kosong                           {f(pl.col('cat').fill_null('') == ''):.3f}")
        xc = x.join(ucat, on=["user_id", "cat"], how="semi").height / m
        xc7 = x.join(ucat7, on=["user_id", "cat"], how="semi").height / m
        xb = x.join(ubr, on=["user_id", "brand"], how="semi").height / m
        say(f"    kategori = kategori riwayat user          {xc:.3f}  (7 hari terakhir {xc7:.3f})")
        say(f"    brand = brand riwayat user                {xb:.3f}")
        q = x.filter(pl.col("b7").is_not_null()).with_columns(pl.col("b7").rank("dense", descending=True).alias("q"))
        ranks = ibuy7.with_columns(pl.col("b7").rank("ordinal", descending=True).alias("gr"))
        xr = x.join(ranks.select("product_id", "gr"), on="product_id", how="left")["gr"]
        say(f"    rank pop-beli 7hr global: <=150 {(xr <= 150).sum()/m:.3f} | 151-1000 {((xr > 150) & (xr <= 1000)).sum()/m:.3f}"
            f" | 1001-5000 {((xr > 1000) & (xr <= 5000)).sum()/m:.3f} | >5000/0 {(xr.is_null() | (xr > 5000)).sum()/m:.3f}")

    # ---------------- E. explore di kandidat tapi rank >30: fitur apa yang beda
    say("\n[E] Explore di kandidat: hit vs rank>30 (median fitur)")
    cols = ["nsrc", "cv2_r", "c2b_r", "gp_r", "sas_r", "sas_logp", "i_buy7", "i_buyers7", "uc_frac", "same_cat_last", "price_ratio", "ease_s"]
    fr = pl.read_parquet(P.CACHE / f"v4_tgt_{cut}.parquet", columns=["user_id", "product_id"] + [c for c in cols if c != "ease_s"])
    ex = d.filter((pl.col("rep") == 0) & (pl.col("st") != "nocand")).join(fr, on=["user_id", "product_id"], how="left")
    for c in [c for c in cols if c in ex.columns]:
        a = ex.filter(pl.col("hit"))[c].cast(pl.Float64)
        b = ex.filter(~pl.col("hit") & (pl.col("st") == "c31_100"))[c].cast(pl.Float64)
        z = ex.filter(pl.col("st") == "c100plus")[c].cast(pl.Float64)
        say(f"    {c:>15s}: hit med {a.median():>9.3f} (null {a.is_null().mean():.2f}) | r31-100 med {b.median():>9.3f} (null {b.is_null().mean():.2f})"
            f" | r>100 med {z.median():>9.3f} (null {z.is_null().mean():.2f})")
    del fr, ex


    # ---------------- G. jalur co-visit (tanpa top-N) dari riwayat user ke item explore
    say("\n[G] Item explore: ada jalur co-visit 1-hop (user-hari sama, 56 hari) dari item riwayat user?")
    tgt = d.filter(pl.col("rep") == 0).select("user_id", "product_id", "st")
    titems = tgt.select("product_id").unique()
    w = hist.filter(pl.col("day") >= cut - 56).select("user_id", "day", "product_id")
    bk = w.join(w.join(titems, on="product_id", how="semi").rename({"product_id": "b"}), on=["user_id", "day"])
    bk = bk.filter(pl.col("product_id") != pl.col("b")).group_by("b", "product_id").agg(pl.col("user_id").n_unique().alias("w"))
    uh = hist.filter(pl.col("day") >= cut - 28).select("user_id", "product_id").unique()
    link = (tgt.rename({"product_id": "b"}).join(uh, on="user_id").join(bk, on=["b", "product_id"])
              .group_by("user_id", "b").agg(pl.len().alias("nlink"), pl.col("w").max().alias("wmax")))
    tg = tgt.rename({"product_id": "b"}).join(link, on=["user_id", "b"], how="left")
    for st in ("hit", "c31_100", "c100plus", "nocand"):
        x = tg.filter(pl.col("st") == st); m = max(x.height, 1)
        say(f"    {st:>9s}: ada link {x['nlink'].is_not_null().mean():.3f} | link w>=2 {(x['wmax'] >= 2).sum()/m:.3f} | n={x.height:,}")
    # item explore nocand: ada di kategori riwayat? posisi pop di dalam kategori
    cpop = (hist.filter((pl.col("day") >= cut - 14) & (pl.col("buy") == 1)).join(it_cat, on="product_id")
              .group_by("cat", "product_id").len().with_columns(pl.col("len").rank("ordinal", descending=True).over("cat").alias("crk")))
    x = tgt.filter(pl.col("st") == "nocand").join(it_cat, on="product_id", how="left").join(cpop.select("product_id", "crk"), on="product_id", how="left")
    x = x.join(ucat, on=["user_id", "cat"], how="left", coalesce=True) if False else x
    m = x.height
    say(f"    nocand: rank pop-beli-14hr DALAM kategorinya: <=30 {(x['crk'] <= 30).sum()/m:.3f} | 31-100 {((x['crk'] > 30) & (x['crk'] <= 100)).sum()/m:.3f}"
        f" | >100 {(x['crk'] > 100).sum()/m:.3f} | tanpa beli {x['crk'].is_null().mean():.3f}")
    # ---------------- F. repeat miss
    say("\n[F] Repeat yang gagal (bukan hit)")
    rm = d.filter((pl.col("rep") == 1) & ~pl.col("hit"))
    say(f"    {rm.height:,} pasangan ({rm.height/n:.4f}); status: {dict(rm.group_by('st').len().iter_rows())}")
    say(f"    umur interaksi terakhir user-item (hari) median {(cut - rm['last_ui']).median():.0f} | hit median {(cut - d.filter((pl.col('rep') == 1) & pl.col('hit'))['last_ui']).median():.0f}")

OUT.write_text("\n".join(lines), encoding="utf-8")
print("Tersimpan", OUT)
