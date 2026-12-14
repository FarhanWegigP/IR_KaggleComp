"""Blok fitur tambahan v4. Tiap blok: fn(cut, keys) -> DataFrame(user_id, product_id, fitur...).
Hanya memakai data day < cut."""
import numpy as np
import polars as pl

import v2_pipeline as P
import v3_build as B
from v4_lib import block


def _uh(cut, keys):
    ev, _ = P.load()
    return ev.filter(pl.col("day") < cut).join(keys.select("user_id").unique(), on="user_id", how="semi")


@block("ctrans")
def ctrans(cut, keys):
    """Transisi kategori: P(kategori beli | kategori yang disentuh 7 hari sebelumnya), global 56 hari.
    Fitur kandidat = sum_a w_ua * P(cat_cand | a), w_ua = bobot recency kategori a di riwayat user."""
    IF = P.item_f().select("product_id", "cat_id", "cat1_id")
    h = B._ihist(cut).filter(pl.col("day") >= cut - 56).join(IF, on="product_id")
    buys = h.filter(pl.col("buy") == 1).select("user_id", pl.col("day").alias("bd"), pl.col("cat_id").alias("cb"))
    tch = h.select("user_id", "day", pl.col("cat_id").alias("ca")).unique()
    tr = (tch.join(buys, on="user_id").filter((pl.col("bd") - pl.col("day")).is_between(1, 7))
             .select("user_id", "bd", "ca", "cb").unique()
             .group_by("ca", "cb").len())
    tr = tr.with_columns((pl.col("len") / pl.col("len").sum().over("ca")).cast(pl.Float32).alias("pt"))
    # prior kategori beli (untuk lift)
    pb = buys.group_by("cb").len().with_columns((pl.col("len") / pl.col("len").sum()).alias("pb")).select("cb", "pb")
    tr = tr.join(pb, on="cb").with_columns((pl.col("pt") / pl.col("pb")).cast(pl.Float32).alias("lift"))
    uh = _uh(cut, keys).join(IF, on="product_id")
    uc = (uh.group_by("user_id", "cat_id").agg((1.0 / (1 + (cut - pl.col("day")) / 3.0)).sum().alias("w"))
            .with_columns((pl.col("w") / pl.col("w").sum().over("user_id")).alias("w")))
    us = (uc.rename({"cat_id": "ca"}).join(tr.select("ca", "cb", "pt", "lift"), on="ca")
            .group_by("user_id", "cb").agg((pl.col("w") * pl.col("pt")).sum().cast(pl.Float32).alias("ct_p"),
                                           (pl.col("w") * pl.col("lift")).sum().cast(pl.Float32).alias("ct_lift")))
    # transisi dari kategori TERAKHIR saja
    last = (uh.sort(["day", "product_id"], descending=[True, False]).group_by("user_id", maintain_order=True).head(1)
              .select("user_id", pl.col("cat_id").alias("ca")))
    ul = last.join(tr.select("ca", "cb", pl.col("pt").alias("ct_last_p")), on="ca").drop("ca")
    k = keys.join(IF.select("product_id", pl.col("cat_id").alias("cb")), on="product_id", how="left")
    return (k.join(us, on=["user_id", "cb"], how="left").join(ul, on=["user_id", "cb"], how="left")
             .select("user_id", "product_id", "ct_p", "ct_lift", "ct_last_p"))


@block("mom")
def mom(cut, keys):
    """Momentum item (share, tanpa hari sale): beli/klik/pembeli unik di 1-3 hari terakhir vs 7/14 hari,
    umur sejak item pertama kali DIBELI, dan konversi klik->beli 3 hari."""
    h = B._ihist(cut).filter(pl.col("day") >= cut - 14)
    tot = {w: h.filter(pl.col("day") >= cut - w).select(pl.col("buy").sum().alias("b"), pl.len().alias("c")).row(0) for w in (2, 3, 7, 14)}
    g = h.group_by("product_id").agg(
        *[(pl.col("buy") * (pl.col("day") >= cut - w)).sum().alias(f"b{w}") for w in (2, 3, 7, 14)],
        *[(pl.col("day") >= cut - w).sum().alias(f"c{w}") for w in (2, 3, 7, 14)],
        pl.col("user_id").filter((pl.col("day") >= cut - 3) & (pl.col("buy") == 1)).n_unique().alias("bu3"),
        pl.col("user_id").filter(pl.col("day") >= cut - 3).n_unique().alias("cu3"))
    g = g.select(
        "product_id",
        ((pl.col("b2") / max(tot[2][0], 1)) / (pl.col("b14") / max(tot[14][0], 1) + 1e-4)).cast(pl.Float32).alias("m_buy_acc2"),
        ((pl.col("b3") / max(tot[3][0], 1)) / (pl.col("b7") / max(tot[7][0], 1) + 1e-4)).cast(pl.Float32).alias("m_buy_acc3"),
        ((pl.col("c2") / max(tot[2][1], 1)) / (pl.col("c14") / max(tot[14][1], 1) + 1e-6)).cast(pl.Float32).alias("m_click_acc2"),
        (pl.col("b3") / (pl.col("c3") + 5)).cast(pl.Float32).alias("m_conv3"),
        (pl.col("bu3") / (pl.col("cu3") + 5)).cast(pl.Float32).alias("m_uconv3"),
        (pl.col("cu3") / max(tot[3][1], 1) * 1e4).cast(pl.Float32).alias("m_users3"))
    ih = B._ihist(cut)
    fb = ih.filter(pl.col("buy") == 1).group_by("product_id").agg((cut - pl.col("day").min()).cast(pl.Int16).alias("m_first_buy_age"))
    return keys.join(g, on="product_id", how="left").join(fb, on="product_id", how="left")


@block("uprof")
def uprof(cut, keys):
    """Kecocokan kandidat dengan 5 item terakhir user: kategori/brand/harga, dan apakah kandidat
    satu kategori dengan item yang masih di keranjang (belum dibeli)."""
    IF = P.item_f()
    uh = _uh(cut, keys)
    last = (uh.group_by("user_id", "product_id").agg(pl.col("day").max().alias("d"), pl.col("cart").max().alias("c"),
                                                    pl.col("buy").max().alias("b"))
              .sort(["user_id", "d", "product_id"], descending=[False, True, False])
              .group_by("user_id", maintain_order=True).head(5).join(IF, on="product_id", how="left"))
    lc = last.group_by("user_id", "cat_id").agg(pl.len().cast(pl.Int8).alias("p_cat5"),
                                                (pl.col("c") * (1 - pl.col("b"))).max().cast(pl.Int8).alias("p_cat_cartpend"))
    lb = last.drop_nulls("brand_id").group_by("user_id", "brand_id").agg(pl.len().cast(pl.Int8).alias("p_brand5"))
    lp = last.group_by("user_id").agg(pl.col("price").median().alias("_pm"), pl.col("d").max().alias("_d"))
    k = keys.join(IF, on="product_id", how="left")
    out = (k.join(lc, on=["user_id", "cat_id"], how="left").join(lb, on=["user_id", "brand_id"], how="left")
             .join(lp, on="user_id", how="left")
             .with_columns((pl.col("price") / pl.col("_pm")).log().abs().cast(pl.Float32).alias("p_logprice_dist5")))
    return out.select("user_id", "product_id", "p_cat5", "p_cat_cartpend", "p_brand5", "p_logprice_dist5")


_EASE = {}


@block("ease")
def ease(cut, keys):
    """Skor EASE (v4_ease) untuk setiap kandidat: ease_s, ease_rel, ease_rk."""
    import v4_ease
    src = _EASE.setdefault("s", v4_ease.EaseSource())
    if cut not in src._c:
        src.release()
    out = src.pair_feats(cut, keys)
    return keys.with_columns([pl.Series(k, v) for k, v in out.items()])


@block("nwb")
def nwb(cut, keys):
    """Skor model NWB-2 (v6, dilatih dari nol dengan data < cut): nwb_s, nwb_lp, nwb_rk, nwb_gap."""
    import v6_feat
    return v6_feat.pair_feats(cut, keys)


@block("segpop")
def segpop(cut, keys):
    """v7: popularitas item PER SEGMEN PEMBELI (14 hari, tanpa hari sale).
    Untuk tiap pembelian (u,i,d): explore? (interaksi pertama u-i di hari d), gap sejak hari aktif
    sebelumnya (segmen 0: <=3, 1: 4-14, 2: >14/user baru), user ringan (<=2 event sebelum d).
    Fitur item: fraksi beli explore/dorman/ringan (dihaluskan), share beli explore 7 hari,
    share & lift item di segmen user sendiri (segmen user dihitung dari cut - hari aktif terakhir)."""
    ev, _ = P.load()
    full = ev.filter(pl.col("day") < cut)
    W = 14
    buys = B._ihist(cut).filter((pl.col("day") >= cut - W) & (pl.col("buy") == 1)).select("user_id", "product_id", "day").unique()
    bu = buys.select("user_id").unique()
    fu = full.join(bu, on="user_id", how="semi")
    first = fu.group_by("user_id", "product_id").agg(pl.col("day").min().alias("fd"))
    ud = (fu.group_by("user_id", "day").len().sort("user_id", "day")
            .with_columns(pl.col("day").shift(1).over("user_id").alias("prev"),
                          (pl.col("len").cum_sum().over("user_id") - pl.col("len")).alias("nprior")))
    b = (buys.join(first, on=["user_id", "product_id"], how="left").join(ud.select("user_id", "day", "prev", "nprior"), on=["user_id", "day"], how="left")
             .with_columns((pl.col("fd") >= pl.col("day")).cast(pl.Int8).alias("xb"),
                           (pl.col("day") - pl.col("prev")).fill_null(999).alias("gap"),
                           (pl.col("nprior") <= 2).cast(pl.Int8).alias("light"))
             .with_columns(pl.when(pl.col("gap") <= 3).then(0).when(pl.col("gap") <= 14).then(1).otherwise(2).cast(pl.Int8).alias("seg")))
    m_x, m_d, m_l = b["xb"].mean(), (b["seg"] == 2).mean(), b["light"].mean()
    K = 5.0
    it = b.group_by("product_id").agg(pl.len().alias("nb"), pl.col("xb").sum().alias("nx"), (pl.col("seg") == 2).sum().alias("nd"),
                                      pl.col("light").sum().alias("nl"),
                                      (pl.col("xb") * (pl.col("day") >= cut - 7)).sum().alias("nx7"))
    tx7 = max(int(it["nx7"].sum()), 1)
    it = it.select("product_id",
                   ((pl.col("nx") + K * m_x) / (pl.col("nb") + K)).cast(pl.Float32).alias("sp_xfrac"),
                   ((pl.col("nd") + K * m_d) / (pl.col("nb") + K)).cast(pl.Float32).alias("sp_dormfrac"),
                   ((pl.col("nl") + K * m_l) / (pl.col("nb") + K)).cast(pl.Float32).alias("sp_lightfrac"),
                   (pl.col("nx7") / tx7 * 1e4).cast(pl.Float32).alias("sp_xshare7"))
    segtot = b.group_by("seg").len().rename({"len": "st"})
    gtot = b.height
    isg = (b.group_by("product_id", "seg").len().join(segtot, on="seg")
             .join(b.group_by("product_id").len().rename({"len": "ig"}), on="product_id")
             .with_columns((pl.col("len") / pl.col("st") * 1e4).cast(pl.Float32).alias("sp_seg_share"),
                           ((pl.col("len") / pl.col("st")) / (pl.col("ig") / gtot)).cast(pl.Float32).alias("sp_seg_lift"))
             .select("product_id", "seg", "sp_seg_share", "sp_seg_lift"))
    useg = (full.join(keys.select("user_id").unique(), on="user_id", how="semi").group_by("user_id")
                .agg((cut - pl.col("day").max()).alias("ug"))
                .with_columns(pl.when(pl.col("ug") <= 3).then(0).when(pl.col("ug") <= 14).then(1).otherwise(2).cast(pl.Int8).alias("seg"))
                .select("user_id", "seg"))
    out = (keys.join(useg, on="user_id", how="left").join(it, on="product_id", how="left")
               .join(isg, on=["product_id", "seg"], how="left").drop("seg"))
    return out


@block("sasb")
def sasb(cut, keys):
    """v9: skor SASRec BESAR (d256, len128, ep8; cache/sas_{cut}big.pt): sasb_logp, sasb_gap."""
    import v3_sasrec as S
    old_cfg, old_tag = dict(S.CFG), S.SAS_TAG
    S.CFG.update(d=256, maxlen=128, epochs=8, bs=512, nneg=4096); S.SAS_TAG = "big"
    try:
        lp, gap = S.SasSource().score_pairs(cut, keys.select("user_id", "product_id"))
    finally:
        S.CFG.clear(); S.CFG.update(old_cfg); S.SAS_TAG = old_tag
    return keys.select("user_id", "product_id").with_columns(pl.Series("sasb_logp", lp), pl.Series("sasb_gap", gap))


@block("tlin")
def tlin(cut, keys):
    """v9: regresi linear temporal riwayat 28 hari -> beli 7 hari (v9_tlin, λ=30000): tl_s, tl_rel, tl_rk."""
    import v9_tlin
    v9_tlin.CFG["lam"] = 30000.0
    return v9_tlin.pair_feats(cut, keys)
