"""Fase 0: reproduksi v1 di 2 cut validasi (71, 78) + analisa error lengkap.

Jalankan:  python v2_phase0.py            (hasil ke output/phase0_report.txt)
"""
import sys
import time
import polars as pl
import v2_pipeline as P

VAL_CUTS = [71, 78]
USE_XGB = "--xgb" in sys.argv

out_lines = []
def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    out_lines.append(s)

def pct(x):
    return f"{x:6.1%}"

pl.Config.set_tbl_rows(40); pl.Config.set_tbl_width_chars(200); pl.Config.set_fmt_str_lengths(40)


def bucket(col, edges, labels):
    e = pl.when(pl.col(col).is_null()).then(pl.lit("null"))
    for hi, lab in zip(edges, labels):
        e = e.when(pl.col(col) <= hi).then(pl.lit(lab))
    return e.otherwise(pl.lit(labels[-1] if len(labels) > len(edges) else f">{edges[-1]}"))


def run_cut(vc):
    T = time.time()
    say(f"\n{'='*90}\nVALIDASI CUT {vc}  (train cuts {[vc-21, vc-14, vc-7]})\n{'='*90}")
    pv = P.CACHE / f"phase0_pred_{vc}.parquet"
    tv = P.week_target(vc)
    if pv.exists():
        va = pl.read_parquet(pv)
    else:
        tr = P.train_frame([vc - 21, vc - 14, vc - 7])
        feats = [c for c in tr.columns if c not in P.EXCLUDE]
        say(f"train: {tr.height:,} baris, {len(feats)} fitur")
        va = P.build(vc, tv["user_id"].unique(), "tgt")
        m = P.fit_lgb(tr, feats)
        va = va.with_columns(pl.Series("s_lgb", P.predict(m, va, feats)))
        if USE_XGB and P.HAS_XGB:
            mx = P.fit_xgb(tr, feats)
            va = va.with_columns(pl.Series("s_xgb", P.predict(mx, va, feats)))
        imp = sorted(zip(m.booster_.feature_importance("gain"), feats), reverse=True)
        say("Top-15 fitur (gain):", ", ".join(n for _, n in imp[:15]))
        say("Fitur paling lemah  :", ", ".join(n for _, n in imp[-8:]))
        va = P.add_rank(va, "s_lgb")
        va.write_parquet(pv)
        del tr
    say(f"waktu {time.time()-T:.0f}s")

    # ------------------------------------------------------------ A. ringkasan
    lab = va.join(tv.with_columns(pl.lit(1, pl.Int8).alias("y")), on=["user_id", "product_id"], how="left") \
            .with_columns(pl.col("y").fill_null(0))
    N = tv.height
    users = lab.select("user_id", "u_age", "u_n", "u_buy", "u_cart", "u_days", "u_items").unique("user_id")

    t = (tv.join(lab.select("user_id", "product_id", "pred_rank", "is_repeat", *P.SRC_COLS,
                            "ui_age", "ui_n", "ui_buy", "ui_cart", "ui_cart_pending", "cv_rank", "c2b_rank",
                            "i_buy7", "i_pop_rank"),
                 on=["user_id", "product_id"], how="left")
           .with_columns(pl.col("pred_rank").is_not_null().alias("in_cand"),
                         (pl.col("pred_rank") <= P.TOP_N).fill_null(False).alias("hit")))
    # repeat = pernah disentuh user sebelum cut (independen dari kandidat)
    ev, _ = P.load()
    seen = ev.filter(pl.col("day") < vc).select("user_id", "product_id").unique().with_columns(pl.lit(True).alias("rep"))
    t = t.join(seen, on=["user_id", "product_id"], how="left").with_columns(pl.col("rep").fill_null(False))
    t = t.join(users, on="user_id", how="left")

    say(f"\n[A] RINGKASAN  ({N:,} pasangan beli, {tv['user_id'].n_unique():,} user, "
        f"{va.height / tv['user_id'].n_unique():.0f} kandidat/user)")
    say(f"  recall@30 LGB          : {t['hit'].mean():.4f}")
    if "s_xgb" in va.columns:
        say(f"  recall@30 XGB          : {P.recall_at_k(va, 's_xgb', tv):.4f}")
    say(f"  recall kandidat (bound): {t['in_cand'].mean():.4f}   -> ranker ambil {t['hit'].mean()/t['in_cand'].mean():.1%}")
    for k in [10, 20, 30, 50, 100, 200]:
        say(f"    recall@{k:<4d}: {(t['pred_rank'] <= k).fill_null(False).mean():.4f}")

    # ------------------------------------------------------------ B. status per tipe
    say("\n[B] STATUS PEMBELIAN  (hit / di kandidat tapi rank>30 / tidak ada di kandidat)")
    sb = (t.with_columns(pl.when(pl.col("hit")).then(pl.lit("1_hit"))
                           .when(pl.col("in_cand")).then(pl.lit("2_cand_miss"))
                           .otherwise(pl.lit("3_no_cand")).alias("status"),
                         pl.when(pl.col("rep")).then(pl.lit("repeat")).otherwise(pl.lit("explore")).alias("tipe"))
           .group_by("tipe", "status").len().with_columns((pl.col("len") / N).alias("frac_total"))
           .sort("tipe", "status"))
    say(sb)
    for tp in ["repeat", "explore"]:
        s = t.filter(pl.col("rep") == (tp == "repeat"))
        say(f"  {tp:8s}: share {s.height/N:.3f} | recall dalam tipe {s['hit'].mean():.3f} | "
            f"cand recall dalam tipe {s['in_cand'].mean():.3f}")

    # ------------------------------------------------------------ C. rank pembelian yang di kandidat tapi miss
    say("\n[C] RANK PREDIKSI untuk pembelian di kandidat tapi rank>30")
    cm = t.filter(pl.col("in_cand") & ~pl.col("hit"))
    say(cm.with_columns(bucket("pred_rank", [50, 100, 150, 200, 300], ["31-50", "51-100", "101-150", "151-200", "201-300", ">300"]).alias("rk"))
          .group_by("rep", "rk").len().sort("rep", "rk").with_columns((pl.col("len") / N).alias("frac_total")))

    # ------------------------------------------------------------ D. sumber kandidat
    say("\n[D] SUMBER KANDIDAT  (cover = recall sumber, uniq = hanya sumber ini yang punya, "
        "prec = %kandidat sumber yang positif, hit = %positif sumber yang masuk top30)")
    rows = []
    for s in P.SRC_COLS:
        others = [o for o in P.SRC_COLS if o != s]
        cov = t.filter(pl.col(s) == 1)
        uniq = cov.filter(pl.sum_horizontal(others) == 0)
        ncand = lab.filter(pl.col(s) == 1)
        rows.append((s, cov.height / N, uniq.height / N, ncand.height / lab["user_id"].n_unique(),
                     ncand["y"].mean(), cov["hit"].mean() if cov.height else 0))
    say(pl.DataFrame(rows, schema=["src", "cover", "uniq", "cand/user", "prec", "hit"], orient="row"))
    say("  jumlah sumber yang mengusulkan positif:")
    say(t.filter(pl.col("in_cand")).with_columns(pl.sum_horizontal(P.SRC_COLS).alias("nsrc"))
          .group_by("nsrc").agg(pl.len(), pl.col("hit").mean().alias("hit_rate")).sort("nsrc"))

    # ------------------------------------------------------------ E. segmen user
    say("\n[E] SEGMEN USER")
    def seg(col, edges, labels, title):
        g = (t.with_columns(bucket(col, edges, labels).alias("seg"))
              .group_by("seg").agg(pl.len().alias("n_pairs"), pl.col("user_id").n_unique().alias("users"),
                                   pl.col("hit").mean().alias("recall"), pl.col("in_cand").mean().alias("cand_rec"),
                                   pl.col("rep").mean().alias("rep_share"))
              .with_columns((pl.col("n_pairs") / N).alias("share"),
                            ((1 - pl.col("recall")) * pl.col("n_pairs") / N).alias("lost"))
              .sort("seg"))
        say(f"  -- {title}"); say(g)
    seg("u_age", [0, 1, 3, 7, 14, 28], ["a_0", "b_1", "c_2-3", "d_4-7", "e_8-14", "f_15-28", "g_29+"], "hari sejak event terakhir user (u_age-1)")
    seg("u_n", [2, 5, 10, 30, 100], ["a_1-2", "b_3-5", "c_6-10", "d_11-30", "e_31-100", "f_100+"], "jumlah event user")
    seg("u_buy", [0, 1, 3], ["a_0", "b_1", "c_2-3", "d_4+"], "jumlah beli user sebelum cut")
    nb = tv.group_by("user_id").len().rename({"len": "nbuy_tgt"})
    t = t.join(nb, on="user_id")
    seg("nbuy_tgt", [1, 2, 4], ["a_1", "b_2", "c_3-4", "d_5+"], "jumlah barang dibeli user di minggu target")

    # ------------------------------------------------------------ F. repeat: detail
    say("\n[F] REPEAT: hit rate menurut umur interaksi user-item & status cart/buy")
    r = t.filter(pl.col("rep"))
    say(r.with_columns(bucket("ui_age", [1, 2, 3, 7, 14, 28], ["a_1", "b_2", "c_3", "d_4-7", "e_8-14", "f_15-28", "g_29+"]).alias("age"))
          .group_by("age").agg(pl.len(), pl.col("hit").mean().alias("recall")).sort("age"))
    say(r.group_by(pl.col("ui_buy").fill_null(0).clip(0, 2).alias("ui_buy"), pl.col("ui_cart_pending").fill_null(0))
          .agg(pl.len(), pl.col("hit").mean().alias("recall")).sort("ui_buy", "ui_cart_pending"))
    # berapa item riwayat yang dimiliki user yang beli repeat (berapa yang 'bersaing')
    say("  jumlah item unik di riwayat user (u_items) vs recall repeat:")
    say(r.with_columns(bucket("u_items", [5, 10, 30, 100], ["a_1-5", "b_6-10", "c_11-30", "d_31-100", "e_100+"]).alias("ni"))
          .group_by("ni").agg(pl.len(), pl.col("hit").mean().alias("recall")).sort("ni"))

    # ------------------------------------------------------------ G. explore yang tidak masuk kandidat
    say("\n[G] EXPLORE yang TIDAK ada di kandidat: karakteristik item")
    _, items = P.load()
    ex = t.filter(~pl.col("rep") & ~pl.col("in_cand")).select("user_id", "product_id")
    hist = ev.filter(pl.col("day") < vc)
    ist = hist.group_by("product_id").agg(pl.len().alias("ic_all"), pl.col("buy").sum().alias("ib_all"),
                                          ((pl.col("day") >= vc - 7) * pl.col("buy")).sum().alias("ib7"),
                                          (pl.col("day") >= vc - 7).sum().alias("ic7"),
                                          (vc - pl.col("day").min()).alias("i_first_age"))
    ex = ex.join(ist, on="product_id", how="left").fill_null(0)
    ne = ex.height
    say(f"  n = {ne:,} ({ne/N:.1%} dari semua pembelian)")
    say(f"  item belum pernah muncul sama sekali : {(ex['ic_all'] == 0).mean():.1%}")
    say(f"  item belum pernah dibeli siapa pun   : {(ex['ib_all'] == 0).mean():.1%}")
    say(f"  item baru (muncul pertama <=7 hari)  : {((ex['i_first_age'] <= 7) & (ex['ic_all'] > 0)).mean():.1%}")
    say(f"  item tanpa beli 7 hari terakhir      : {(ex['ib7'] == 0).mean():.1%}")
    say(f"  item tanpa klik 7 hari terakhir      : {(ex['ic7'] == 0).mean():.1%}")
    itf = items.select("product_id", "cat_id", "cat1_id", "brand_id", "cat")
    uh_cat = hist.join(t.select("user_id").unique(), on="user_id", how="semi").join(itf, on="product_id") \
                 .select("user_id", "cat_id").unique().with_columns(pl.lit(1).alias("same_cat"))
    uh_cat1 = hist.join(t.select("user_id").unique(), on="user_id", how="semi").join(itf, on="product_id") \
                  .select("user_id", "cat1_id").unique().with_columns(pl.lit(1).alias("same_cat1"))
    exc = ex.join(itf, on="product_id", how="left")
    exc = exc.join(uh_cat, on=["user_id", "cat_id"], how="left").join(uh_cat1, on=["user_id", "cat1_id"], how="left")
    say(f"  kategori item kosong                 : {(exc['cat'].fill_null('>>') == '>>').mean():.1%}")
    say(f"  kategori lengkap sama dgn riwayat    : {exc['same_cat'].fill_null(0).mean():.1%}")
    say(f"  kategori level-1 sama dgn riwayat    : {exc['same_cat1'].fill_null(0).mean():.1%}")
    say("  sebaran popularitas (beli 7 hari) item ini:")
    say(ex.with_columns(bucket("ib7", [0, 1, 3, 10, 30, 100], ["a_0", "b_1", "c_2-3", "d_4-10", "e_11-30", "f_31-100", "g_100+"]).alias("b7"))
          .group_by("b7").len().with_columns((pl.col("len") / ne).alias("frac")).sort("b7"))

    # ------------------------------------------------------------ H. komposisi top30
    say("\n[H] KOMPOSISI TOP-30 yang diprediksi")
    top = lab.filter(pl.col("pred_rank") <= P.TOP_N)
    comp = top.group_by("user_id").agg(pl.col("is_repeat").sum().alias("n_rep"), pl.len().alias("n"))
    say(f"  rata-rata slot repeat per user: {comp['n_rep'].mean():.2f}  (median {comp['n_rep'].median()})")
    say(f"  presisi slot repeat : {top.filter(pl.col('is_repeat') == 1)['y'].mean():.4f}")
    say(f"  presisi slot explore: {top.filter(pl.col('is_repeat') == 0)['y'].mean():.4f}")
    say("  presisi per posisi rank (1..30, dikelompokkan):")
    say(top.with_columns(bucket("pred_rank", [1, 3, 5, 10, 20, 30], ["01", "02-03", "04-05", "06-10", "11-20", "21-30"]).alias("pos"))
           .group_by("pos").agg(pl.col("y").mean().alias("prec"), pl.col("y").sum().alias("hits")).sort("pos"))
    say("  pengguna slot oleh sumber (top30):")
    say(top.select([pl.col(s).mean().alias(s) for s in P.SRC_COLS]))
    return t


if __name__ == "__main__":
    T0 = time.time()
    res = {}
    for vc in VAL_CUTS:
        res[vc] = run_cut(vc)
    say(f"\nRINGKASAN: " + " | ".join(f"cut {c}: recall {r['hit'].mean():.4f}, cand {r['in_cand'].mean():.4f}" for c, r in res.items()))
    say(f"total {time.time()-T0:.0f}s")
    (P.OUT_DIR / "phase0_report.txt").write_text("\n".join(out_lines), encoding="utf-8")
