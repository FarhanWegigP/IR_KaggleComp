"""v3: kandidat lebih banyak (multi-sumber) + fitur lebih kaya.

Alur build untuk satu `cut`:
  1. cands(cut, users)  -> (user_id, product_id, <src>_s skor, <src>_r rank) untuk semua sumber
  2. (opsional, training) label + downsample negatif SEBELUM fitur (hemat RAM)
  3. features(cut, cand) -> join fitur user / item / user-item / afinitas
Semua info hanya dari day < cut.
"""
import gc
import time
import numpy as np
import polars as pl
import v2_pipeline as P

CFG = dict(
    N_CV1=100,          # v1: covis klik same-day, 10 pemicu terakhir
    N_CV2=150,          # covis berbobot tipe, gap<=3 hari, semua pemicu
    N_C2B=60,           # click->buy dalam: semua pemicu
    N_B2B=40,           # buy->buy +-14 hari
    N_GP=400,           # global buy-pop 7 hari
    N_TR=100,           # trending: buy 2 hari terakhir
    N_CAT=40, N_UCAT=5,  # top-40 per kategori, 5 kategori teratas user
    N_BR=20, N_UBR=5,
    MAX_TRIG=40,
    NORM=True,           # (B) count mentah -> share terhadap total jendela yang sama (regime shift 16 Des)
    SALE_DAYS=(45, 47),  # (A) mega-sale 15-17 Nov: dikeluarkan dari c2b/b2b; None = tidak
)
SOURCES = ["ui", "cv1", "cv2", "c2b", "b2b", "gp", "tr", "cat", "br"]
EXTRA_SOURCES = []      # diisi dari luar (mis. embedding): list nama; dataframe lewat argumen extra=


def _ihist(cut):
    """Riwayat untuk agregat LEVEL ITEM/COVIS: day < cut, tanpa hari mega-sale (K2)."""
    ev, _ = P.load()
    h = ev.filter(pl.col("day") < cut)
    if CFG["SALE_DAYS"]:
        h = h.filter(~pl.col("day").is_between(*CFG["SALE_DAYS"]))
    return h


def _topn_user(df, score, n, name):
    """Top-n per user, tie dipecah dengan product_id (reproducible)."""
    return (df.sort([score, "product_id"], descending=[True, False]).group_by("user_id", maintain_order=True).head(n)
              .with_columns(pl.col(score).cast(pl.Float32).alias(f"{name}_s"),
                            pl.int_range(1, pl.len() + 1).over("user_id").cast(pl.Int16).alias(f"{name}_r"))
              .select("user_id", "product_id", f"{name}_s", f"{name}_r"))


FULL = {}   # skor penuh (tanpa top-n) per sumber covis, dipakai sebagai fitur untuk SEMUA kandidat


def _score_from(trig, cv, n, name):
    """trig: (user_id, product_id, tw); cv: (product_id, p2, w) -> top-n per user.
    Skor penuh disimpan di FULL[name] (kolom {name}_full, {name}_rel = skor / skor maks user, {name}_nt = #pemicu)."""
    s = (trig.join(cv, on="product_id").group_by("user_id", "p2")
             .agg((pl.col("w") * pl.col("tw")).sum().alias("sc"), pl.len().cast(pl.Int16).alias(f"{name}_nt"))
             .rename({"p2": "product_id"}))
    FULL[name] = s.select("user_id", "product_id",
                          (pl.col("sc") / pl.col("sc").max().over("user_id")).cast(pl.Float32).alias(f"{name}_rel"),
                          f"{name}_nt")
    return _topn_user(s, "sc", n, name)


def covis_matrices(cut):
    """Matriks co-visitation item->item dari SEMUA user (day < cut, tanpa hari sale)."""
    hist = _ihist(cut)
    out = {}
    # cv1 (= v1): klik same-day, 28 hari, top30/item
    x = hist.filter(pl.col("day") >= cut - 28).select("user_id", "day", "product_id")
    x = x.join(x.group_by("user_id", "day").len().filter(pl.col("len") <= 30), on=["user_id", "day"], how="semi")
    out["cv1"] = (x.join(x, on=["user_id", "day"]).filter(pl.col("product_id") != pl.col("product_id_right"))
                    .group_by("product_id", "product_id_right").agg(pl.len().cast(pl.Float32).alias("w"))
                    .rename({"product_id_right": "p2"})
                    .sort(["w", "p2"], descending=[True, False]).group_by("product_id", maintain_order=True).head(30))
    # cv2: gap <=3 hari, bobot (1+3cart+6buy) item tujuan x recency pasangan, 56 hari, top100/item
    lb = 56
    x = hist.filter(pl.col("day") >= cut - lb).select("user_id", "day", "product_id", "cart", "buy")
    x = x.join(x.group_by("user_id", "day").len().filter(pl.col("len") <= 30), on=["user_id", "day"], how="semi")
    a = x.select("user_id", "day", "product_id")
    b = x.select("user_id", pl.col("day").alias("d2"), pl.col("product_id").alias("p2"), "cart", "buy")
    out["cv2"] = (a.join(b, on="user_id")
                    .filter(((pl.col("d2") - pl.col("day")).abs() <= 3) & (pl.col("product_id") != pl.col("p2")))
                    .group_by("product_id", "p2")
                    .agg(((1 + 3 * pl.col("cart") + 6 * pl.col("buy")) *
                          (1 + (pl.col("day") - (cut - lb)) / lb)).sum().cast(pl.Float32).alias("w"))
                    .sort(["w", "p2"], descending=[True, False]).group_by("product_id", maintain_order=True).head(100))
    del a, b, x; gc.collect()
    # c2b: klik A lalu beli B dalam 0..3 hari, 56 hari, top100/item
    hs = hist
    cl = hs.filter(pl.col("day") >= cut - 56).select("user_id", "day", "product_id")
    bb = hs.filter((pl.col("day") >= cut - 56) & (pl.col("buy") == 1)).select("user_id", pl.col("day").alias("d2"), pl.col("product_id").alias("p2"))
    out["c2b"] = (cl.join(bb, on="user_id")
                    .filter((pl.col("d2") - pl.col("day")).is_between(0, 3) & (pl.col("product_id") != pl.col("p2")))
                    .group_by("product_id", "p2").agg(pl.len().cast(pl.Float32).alias("w"))
                    .sort(["w", "p2"], descending=[True, False]).group_by("product_id", maintain_order=True).head(100))
    # b2b: beli A & beli B dalam +-14 hari, 84 hari
    bb2 = hs.filter((pl.col("day") >= cut - 84) & (pl.col("buy") == 1)).select("user_id", "day", "product_id")
    out["b2b"] = (bb2.join(bb2.rename({"day": "d2", "product_id": "p2"}), on="user_id")
                     .filter(((pl.col("d2") - pl.col("day")).abs() <= 14) & (pl.col("product_id") != pl.col("p2")))
                     .group_by("product_id", "p2").agg(pl.len().cast(pl.Float32).alias("w"))
                     .sort(["w", "p2"], descending=[True, False]).group_by("product_id", maintain_order=True).head(50))
    del cl, bb, bb2; gc.collect()
    return out


def cands(cut, users, extra=None):
    """Kandidat semua sumber. extra: dict name -> DataFrame(user_id, product_id, score)."""
    ev, _ = P.load()
    IF = P.item_f()
    c = CFG
    hist = ev.filter(pl.col("day") < cut)
    U = pl.DataFrame({"user_id": users.cast(pl.Int32)})
    uh = hist.join(U, on="user_id", how="semi")

    srcs = {}
    # ui: semua item riwayat; skor = decay
    uis = uh.group_by("user_id", "product_id").agg(
        (np.e ** (-(cut - pl.col("day")) / 7.0)).sum().alias("sc"))
    srcs["ui"] = _topn_user(uis, "sc", 10_000, "ui")

    cv = covis_matrices(cut)
    # pemicu v1: 10 item terbaru, bobot 1/r
    last = (uh.group_by("user_id", "product_id").agg(pl.col("day").max().alias("d"), pl.col("cart").max().alias("c"))
              .sort(["user_id", "d", "product_id"], descending=[False, True, False]))
    t10 = last.group_by("user_id", maintain_order=True).head(10).with_columns(
        (1.0 / (pl.col("product_id").cum_count().over("user_id"))).alias("tw"))
    srcs["cv1"] = _score_from(t10, cv["cv1"], c["N_CV1"], "cv1")
    # pemicu all: MAX_TRIG terbaru, bobot recency x (1+cart)
    tall = last.group_by("user_id", maintain_order=True).head(c["MAX_TRIG"]).with_columns(
        ((1 + pl.col("c")) / (1 + (cut - pl.col("d")) / 7.0)).alias("tw"))
    srcs["cv2"] = _score_from(tall, cv["cv2"], c["N_CV2"], "cv2")
    srcs["c2b"] = _score_from(tall, cv["c2b"], c["N_C2B"], "c2b")
    srcs["b2b"] = _score_from(tall, cv["b2b"], c["N_B2B"], "b2b")
    del cv; gc.collect()

    b = _ihist(cut).filter(pl.col("buy") == 1)
    gp = (b.filter(pl.col("day") >= cut - 7).group_by("product_id").len()
           .sort(["len", "product_id"], descending=[True, False]).head(c["N_GP"])
           .with_columns(pl.col("len").cast(pl.Float32).alias("gp_s"),
                         pl.int_range(1, pl.len() + 1).cast(pl.Int16).alias("gp_r")).drop("len"))
    srcs["gp"] = U.join(gp, how="cross")
    tr = (b.filter(pl.col("day") >= cut - 2).group_by("product_id").len()
           .sort(["len", "product_id"], descending=[True, False]).head(c["N_TR"])
           .with_columns(pl.col("len").cast(pl.Float32).alias("tr_s"),
                         pl.int_range(1, pl.len() + 1).cast(pl.Int16).alias("tr_r")).drop("len"))
    srcs["tr"] = U.join(tr, how="cross")

    # kategori/brand teratas user (bobot recency), lalu item terlaris per kategori/brand
    uhf = uh.join(IF, on="product_id").with_columns((1.0 / (1 + (cut - pl.col("day")) / 7.0)).alias("tw"))
    ucat = (uhf.group_by("user_id", "cat_id").agg(pl.col("tw").sum().alias("cw"))
               .sort(["cw", "cat_id"], descending=[True, False]).group_by("user_id", maintain_order=True).head(c["N_UCAT"]))
    cp = (b.filter(pl.col("day") >= cut - 14).join(IF, on="product_id")
            .group_by("cat_id", "product_id").len().sort(["len", "product_id"], descending=[True, False])
            .group_by("cat_id", maintain_order=True).head(c["N_CAT"]))
    srcs["cat"] = _topn_user(ucat.join(cp, on="cat_id").with_columns((pl.col("cw") * pl.col("len")).alias("sc")),
                             "sc", 10_000, "cat")
    ubr = (uhf.drop_nulls("brand_id").group_by("user_id", "brand_id").agg(pl.col("tw").sum().alias("bw"))
              .sort(["bw", "brand_id"], descending=[True, False]).group_by("user_id", maintain_order=True).head(c["N_UBR"]))
    bp = (b.filter(pl.col("day") >= cut - 28).join(IF, on="product_id").drop_nulls("brand_id")
            .group_by("brand_id", "product_id").len().sort(["len", "product_id"], descending=[True, False])
            .group_by("brand_id", maintain_order=True).head(c["N_BR"]))
    srcs["br"] = _topn_user(ubr.join(bp, on="brand_id").with_columns((pl.col("bw") * pl.col("len")).alias("sc")),
                            "sc", 10_000, "br")

    for name, df in (extra or {}).items():
        srcs[name] = _topn_user(df.join(U, on="user_id", how="semi"), "score", 10_000, name)

    cand = None
    for name, df in srcs.items():
        cand = df if cand is None else cand.join(df, on=["user_id", "product_id"], how="full", coalesce=True)
    names = list(srcs)
    cand = cand.with_columns(pl.sum_horizontal([pl.col(f"{n}_r").is_not_null() for n in names]).cast(pl.Int8).alias("nsrc"))
    for name in list(FULL):
        cand = cand.join(FULL.pop(name), on=["user_id", "product_id"], how="left")
    cand = cand.drop([f"{n}_s" for n in ["cv1", "cv2", "c2b", "b2b", "sas", "knn"] if f"{n}_s" in cand.columns])
    gc.collect()
    return cand


def features(cut, cand):
    ev, _ = P.load()
    IF = P.item_f()
    hist = ev.filter(pl.col("day") < cut)
    ih = _ihist(cut)          # agregat level item: tanpa hari sale
    U = cand.select("user_id").unique()
    uh = hist.join(U, on="user_id", how="semi")

    # ---------- user-item
    ui = uh.group_by("user_id", "product_id").agg(
        (cut - pl.col("day").max()).cast(pl.Int16).alias("ui_age"),
        (cut - pl.col("day").min()).cast(pl.Int16).alias("ui_first_age"),
        pl.len().cast(pl.Int16).alias("ui_n"),
        pl.col("cart").sum().cast(pl.Int16).alias("ui_cart"),
        pl.col("buy").sum().cast(pl.Int16).alias("ui_buy"),
        (cut - pl.col("day").filter(pl.col("cart") == 1).max()).cast(pl.Int16).alias("ui_cart_age"),
        (cut - pl.col("day").filter(pl.col("buy") == 1).max()).cast(pl.Int16).alias("ui_buy_age"),
        (pl.col("day") >= cut - 7).sum().cast(pl.Int16).alias("ui_n7"),
        (pl.col("day") >= cut - 2).sum().cast(pl.Int16).alias("ui_n2"),
        ((np.e ** (-(cut - pl.col("day")) / 7.0)) * (1 + 3 * pl.col("cart") + 6 * pl.col("buy"))).sum().cast(pl.Float32).alias("ui_wdecay"))
    ui = ui.with_columns(
        ((pl.col("ui_cart_age").is_not_null()) &
         (pl.col("ui_buy_age").is_null() | (pl.col("ui_cart_age") < pl.col("ui_buy_age")))).cast(pl.Int8).alias("ui_cart_pending"),
        pl.col("ui_age").rank("min").over("user_id").cast(pl.Int16).alias("ui_recency_rank"))

    # ---------- item
    tot = ih.filter(pl.col("day") >= cut - 7).select(pl.col("buy").sum().alias("tb"), pl.len().alias("tc")).row(0)
    pop = ih.filter(pl.col("day") >= cut - 28).group_by("product_id").agg(
        *[((pl.col("buy") * (pl.col("day") >= cut - w)).sum()).cast(pl.Int32).alias(f"i_buy{w}") for w in [1, 2, 3, 7, 14]],
        pl.col("buy").sum().cast(pl.Int32).alias("i_buy28"),
        *[((pl.col("day") >= cut - w).sum()).cast(pl.Int32).alias(f"i_click{w}") for w in [1, 3, 7, 14]],
        pl.len().cast(pl.Int32).alias("i_click28"),
        *[((pl.col("cart") * (pl.col("day") >= cut - w)).sum()).cast(pl.Int32).alias(f"i_cart{w}") for w in [3, 7, 14]],
        pl.col("user_id").filter((pl.col("buy") == 1) & (pl.col("day") >= cut - 7)).n_unique().cast(pl.Int32).alias("i_buyers7"),
        pl.col("user_id").filter(pl.col("day") >= cut - 7).n_unique().cast(pl.Int32).alias("i_users7"))
    pop = pop.with_columns(
        (pl.col("i_buy7") / tot[0] * 1e4).cast(pl.Float32).alias("i_buy7_share"),
        (pl.col("i_click7") / tot[1] * 1e4).cast(pl.Float32).alias("i_click7_share"),
        (pl.col("i_buy3") / (pl.col("i_buy14") + 1)).cast(pl.Float32).alias("i_trend3_14"),
        (pl.col("i_buy7") / (pl.col("i_buy28") + 1)).cast(pl.Float32).alias("i_trend7_28"),
        (pl.col("i_click3") / (pl.col("i_click14") + 1)).cast(pl.Float32).alias("i_click_trend"),
        (pl.col("i_buy14") / (pl.col("i_click14") + 1)).cast(pl.Float32).alias("i_conv14"),
        (pl.col("i_cart14") / (pl.col("i_click14") + 1)).cast(pl.Float32).alias("i_cartrate14"),
        (pl.col("i_buy7") / (pl.col("i_users7") + 1)).cast(pl.Float32).alias("i_conv_u7"),
        pl.col("i_buy7").rank("min", descending=True).cast(pl.Int32).alias("i_pop_rank"))
    ilife = ih.group_by("product_id").agg(
        (cut - pl.col("day").min()).cast(pl.Int16).alias("i_first_age"),
        (cut - pl.col("day").filter(pl.col("buy") == 1).max()).cast(pl.Int16).alias("i_last_buy_age"),
        pl.col("buy").sum().cast(pl.Int32).alias("i_buy_all"))
    # "explore-ability": porsi pembeli item (56 hari) yang SUDAH menyentuh item sebelum hari beli
    h56 = ih.filter(pl.col("day") >= cut - 56)
    fd = h56.group_by("user_id", "product_id").agg(pl.col("day").min().alias("fd"))
    ib = (h56.filter(pl.col("buy") == 1).join(fd, on=["user_id", "product_id"])
             .group_by("product_id").agg((pl.col("fd") < pl.col("day")).mean().cast(pl.Float32).alias("i_prior_frac"),
                                         pl.col("user_id").n_unique().cast(pl.Int32).alias("i_buyers56")))
    # item: rank popularitas di dalam kategorinya
    ipc = (pop.select("product_id", "i_buy14").join(IF.select("product_id", "cat_id"), on="product_id")
              .with_columns(pl.col("i_buy14").rank("min", descending=True).over("cat_id").cast(pl.Int32).alias("i_cat_rank"))
              .select("product_id", "i_cat_rank"))
    # kategori: popularitas + harga
    catpop = (ih.filter(pl.col("day") >= cut - 7).join(IF.select("product_id", "cat_id"), on="product_id")
                 .group_by("cat_id").agg(pl.col("buy").sum().cast(pl.Int32).alias("c_buy7"), pl.len().cast(pl.Int32).alias("c_click7")))
    catprice = IF.group_by("cat_id").agg(pl.col("price").median().alias("c_price_med"))

    # ---------- user
    ufull = uh.join(IF, on="product_id", how="left")
    uf = ufull.group_by("user_id").agg(
        pl.len().cast(pl.Int32).alias("u_n"), pl.col("buy").sum().cast(pl.Int16).alias("u_buy"),
        pl.col("cart").sum().cast(pl.Int16).alias("u_cart"),
        (cut - pl.col("day").max()).cast(pl.Int16).alias("u_age"), (cut - pl.col("day").min()).cast(pl.Int16).alias("u_tenure"),
        pl.col("product_id").n_unique().cast(pl.Int32).alias("u_items"), (pl.col("day") >= cut - 7).sum().cast(pl.Int32).alias("u_n7"),
        (pl.col("day") >= cut - 2).sum().cast(pl.Int32).alias("u_n2"),
        pl.col("day").n_unique().cast(pl.Int16).alias("u_days"), pl.col("price").mean().cast(pl.Float32).alias("u_price"),
        pl.col("price").std().cast(pl.Float32).alias("u_price_std"),
        pl.col("cat_id").n_unique().cast(pl.Int16).alias("u_ncat"),
        (cut - pl.col("day").filter(pl.col("buy") == 1).max()).cast(pl.Int16).alias("u_last_buy_age"),
        (pl.col("cat_id") == pl.col("cat_id").mode().first()).mean().cast(pl.Float32).alias("u_cat_conc"))
    # explore rate user: porsi pembelian lampau yang itemnya baru disentuh hari itu
    ufd = uh.group_by("user_id", "product_id").agg(pl.col("day").min().alias("fd"))
    uex = (uh.filter(pl.col("buy") == 1).join(ufd, on=["user_id", "product_id"])
             .group_by("user_id").agg((pl.col("fd") == pl.col("day")).mean().cast(pl.Float32).alias("u_explore_rate")))
    # item terakhir user (untuk kecocokan kategori/harga)
    lastit = (uh.sort(["day", "buy", "product_id"], descending=[True, True, False]).group_by("user_id", maintain_order=True).head(1)
                .join(IF, on="product_id", how="left")
                .select("user_id", pl.col("cat_id").alias("last_cat"), pl.col("cat1_id").alias("last_cat1"),
                        pl.col("brand_id").alias("last_brand"), pl.col("price").alias("last_price"),
                        pl.col("product_id").alias("last_pid")))
    ucf = (ufull.group_by("user_id", "cat_id")
               .agg(pl.len().cast(pl.Int32).alias("uc_n"), (cut - pl.col("day").max()).cast(pl.Int16).alias("uc_age"),
                    pl.col("buy").sum().cast(pl.Int16).alias("uc_buy")))
    uc1 = ufull.group_by("user_id", "cat1_id").agg(pl.len().cast(pl.Int32).alias("uc1_n"))
    ubf = (ufull.drop_nulls("brand_id").group_by("user_id", "brand_id")
               .agg(pl.len().cast(pl.Int32).alias("ub_n"), (cut - pl.col("day").max()).cast(pl.Int16).alias("ub_age")))

    f = (cand.join(ui, on=["user_id", "product_id"], how="left")
             .join(pop, on="product_id", how="left")
             .join(ilife, on="product_id", how="left")
             .join(ib, on="product_id", how="left")
             .join(ipc, on="product_id", how="left")
             .join(IF, on="product_id", how="left")
             .join(catpop, on="cat_id", how="left")
             .join(catprice, on="cat_id", how="left")
             .join(uf, on="user_id", how="left")
             .join(uex, on="user_id", how="left")
             .join(lastit, on="user_id", how="left")
             .join(ucf, on=["user_id", "cat_id"], how="left")
             .join(uc1, on=["user_id", "cat1_id"], how="left")
             .join(ubf, on=["user_id", "brand_id"], how="left"))
    f = f.with_columns(
        (pl.col("uc_n") / pl.col("u_n")).cast(pl.Float32).alias("uc_frac"),
        (pl.col("uc1_n") / pl.col("u_n")).cast(pl.Float32).alias("uc1_frac"),
        (pl.col("ub_n") / pl.col("u_n")).cast(pl.Float32).alias("ub_frac"),
        (pl.col("price") / pl.col("u_price")).cast(pl.Float32).alias("price_ratio"),
        ((pl.col("price") - pl.col("u_price")) / (pl.col("u_price_std") + 1)).cast(pl.Float32).alias("price_z"),
        (pl.col("price") / pl.col("last_price")).cast(pl.Float32).alias("price_ratio_last"),
        (pl.col("price") / pl.col("c_price_med")).cast(pl.Float32).alias("price_ratio_cat"),
        (pl.col("cat_id") == pl.col("last_cat")).cast(pl.Int8).alias("same_cat_last"),
        (pl.col("cat1_id") == pl.col("last_cat1")).cast(pl.Int8).alias("same_cat1_last"),
        (pl.col("brand_id") == pl.col("last_brand")).cast(pl.Int8).alias("same_brand_last"),
        pl.col("ui_n").is_not_null().cast(pl.Int8).alias("is_repeat"),
    ).drop("last_cat", "last_cat1", "last_brand", "last_price", "last_pid", "c_price_med")
    if CFG["NORM"]:
        f = _normalize(f, cut)
    return f


def _normalize(f, cut):
    """Ganti count mentah item/kategori dengan share (x1e4) terhadap total di jendela yang sama."""
    hist = _ihist(cut)
    tot = {}
    for w in [1, 2, 3, 7, 14, 28, 56, 10_000]:
        h = hist.filter(pl.col("day") >= cut - w)
        r = h.select(pl.col("buy").sum().alias("b"), pl.len().alias("c"), pl.col("cart").sum().alias("ca"),
                     pl.col("user_id").filter(pl.col("buy") == 1).n_unique().alias("bu"),
                     pl.col("user_id").n_unique().alias("u")).row(0, named=True)
        tot[w] = {k: max(v, 1) for k, v in r.items()}
    m = {}
    for w in [1, 2, 3, 7, 14, 28]:
        m[f"i_buy{w}"] = tot[w]["b"]
    for w in [1, 3, 7, 14, 28]:
        m[f"i_click{w}"] = tot[w]["c"]
    for w in [3, 7, 14]:
        m[f"i_cart{w}"] = tot[w]["ca"]
    m.update({"i_buyers7": tot[7]["bu"], "i_users7": tot[7]["u"], "c_buy7": tot[7]["b"], "c_click7": tot[7]["c"],
              "i_buy_all": tot[10_000]["b"], "i_buyers56": tot[56]["bu"], "gp_s": tot[7]["b"], "tr_s": tot[2]["b"]})
    f = f.with_columns([(pl.col(c) / d * 1e4).cast(pl.Float32).alias(c) for c, d in m.items() if c in f.columns])
    return f.drop([c for c in ["cat_s", "br_s", "i_buy7_share", "i_click7_share"] if c in f.columns])


def week_target(cut):
    return P.week_target(cut)


def label(cut, cand):
    t = P.week_target(cut).with_columns(pl.lit(1, pl.Int8).alias("y"))
    return cand.join(t, on=["user_id", "product_id"], how="left").with_columns(pl.col("y").fill_null(0))


def _apply_pairs(cut, f, ext):
    if ext is None:
        return f
    if hasattr(ext, "pair_feats"):
        return f.with_columns([pl.Series(k, v) for k, v in ext.pair_feats(cut, f).items()])
    if not hasattr(ext, "score_pairs"):
        return f
    logp, gap = ext.score_pairs(cut, f)
    return f.with_columns(pl.Series("sas_logp", logp), pl.Series("sas_gap", gap))


def train_part(cut, neg_frac, tag="v3", extra_fn=None, seed=P.SEED):
    p = P.CACHE / f"{tag}_train_{cut}_{neg_frac}.parquet"
    if p.exists():
        return pl.read_parquet(p)
    t = time.time()
    users = P.week_target(cut)["user_id"].unique()
    extra = extra_fn.topk(cut, users) if extra_fn else None
    c = label(cut, cands(cut, users, extra))
    rec = c["y"].sum() / P.week_target(cut).height
    c = c.filter(pl.col("y").max().over("user_id") == 1)
    c = c.filter((pl.col("y") == 1) | (pl.int_range(pl.len()).shuffle(seed=seed + cut) < pl.len() * neg_frac))
    f = _apply_pairs(cut, features(cut, c), extra_fn).with_columns(pl.lit(cut, pl.Int16).alias("cut"))
    f.write_parquet(p)
    print(f"  train cut {cut}: cand recall {rec:.4f} | {f.height:,} baris, {f['y'].sum():,} pos ({time.time()-t:.0f}s)", flush=True)
    return f


def eval_frame(cut, users, tag="v3", extra_fn=None, name="tgt"):
    p = P.CACHE / f"{tag}_{name}_{cut}.parquet"
    if p.exists():
        return pl.read_parquet(p)
    t = time.time()
    extra = extra_fn.topk(cut, users) if extra_fn else None
    f = _apply_pairs(cut, features(cut, cands(cut, users, extra)), extra_fn)
    f.write_parquet(p)
    print(f"  eval cut {cut} ({name}): {f.height:,} baris, {f.height/users.len():.0f}/user ({time.time()-t:.0f}s)", flush=True)
    return f
