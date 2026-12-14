"""v9: ganti blend RRF dengan STACKER (LightGBM) di atas prediksi 15 sumber FINAL7.
Prediksi tiap sumber di cut 71/78 sudah out-of-sample (model dilatih dari cut sebelumnya), jadi stacker dilatih di
satu cut dan diuji di cut lain. Kandidat = item yang masuk top-K di minimal satu sumber.
Fitur: rank tiap sumber, skor RRF FINAL7 + rank-nya, jumlah sumber top-10/30/100, fitur user (v8), is_rep.
python v9_stack.py            -> uji silang 71<->78 (stacker saja & campuran dengan RRF)
python v9_stack.py test OUT   -> latih di 71+78, prediksi test 85 -> output/subs/OUT.csv
"""
import sys, time
import numpy as np, polars as pl, lightgbm as lgb
import v2_pipeline as P, v4_lib as L

SRC = ["v1", "e1b", "e1x", "e3b", "e3x", "e5", "nwb", "f2c", "h1x", "mens", "c1", "wb", "g1", "g2", "rk"]
W7 = np.array([3, 1, 1, 1, 1, 1, 2, 2, 2, 8, 16, 16, 6, 6, 8], dtype=np.float32)
KC = 100      # kandidat: top-KC di minimal satu sumber
USERF = ["u_log_n", "u_log_age", "u_bought", "u_log_items", "u_log_n7"]


def sources(cut):
    def S(n, col="s"):
        f = P.CACHE / f"{n}_{cut}.parquet"
        if n == "phase0_pred" and cut == 85:
            f = P.CACHE / "v1_test_scores.parquet"
        return pl.read_parquet(f, columns=["user_id", "product_id", col]).rename({col: "s"})
    nwb = L.rrf([(P.CACHE / f"v6p_{m}_{cut}.parquet", "s", 1) for m in ("h11", "g12", "g5", "g4a")], k=20)
    wb = (P.CACHE / f"v8p_wbens_{cut}.parquet")
    return [S("phase0_pred", "s_lgb"), S("v4p_e1_xgbbin"), S("v4p_e1_xgb"), S("v4p_e3_xgbbin"), S("v4p_e3_xgb"), S("v4p_e5_lgbnn"),
            nwb.select("user_id", "product_id", "s"), S("v4p_v8f2c_xgbbin"), S("v4p_h1_xgb"), S("v8p_mens"), S("v8p_c1ens"),
            pl.read_parquet(wb).select("user_id", "product_id", "s"), S("v8p_g1"), S("v8p_g2"), S("v8p_x_ranklw")]


def frame(cut):
    d = None
    for i, x in enumerate(sources(cut)):
        x = (x.with_columns(pl.col("s").rank("ordinal", descending=True).over("user_id").alias(f"r{i}"))
              .filter(pl.col(f"r{i}") <= 300).select("user_id", "product_id", pl.col(f"r{i}").cast(pl.Float32)))
        d = x if d is None else d.join(x, on=["user_id", "product_id"], how="full", coalesce=True)
    R = [f"r{i}" for i in range(len(SRC))]
    d = d.filter(pl.min_horizontal(R) <= KC)
    if cut == P.TEST_CUT:
        d = d.join(pl.DataFrame({"user_id": P.sub_users()}).with_columns(pl.col("user_id").cast(d["user_id"].dtype)), on="user_id", how="semi")
    d = d.with_columns(
        pl.sum_horizontal([pl.lit(float(w)) / (20 + pl.col(r).fill_null(1e9)) for w, r in zip(W7, R)]).alias("rrf"),
        *[pl.sum_horizontal([(pl.col(r) <= k).fill_null(False).cast(pl.Int8) for r in R]).alias(f"n{k}") for k in (10, 30, 100)],
        pl.min_horizontal(R).alias("rmin"), pl.mean_horizontal([pl.col(r).fill_null(301) for r in R]).alias("rmean"))
    d = d.with_columns(pl.col("rrf").rank("ordinal", descending=True).over("user_id").cast(pl.Float32).alias("rrf_r"))
    u = pl.read_parquet(P.CACHE / f"v8_{cut}.parquet", columns=["user_id", "product_id", "is_rep"] + USERF)
    d = d.join(u.select(["user_id"] + USERF).unique("user_id"), on="user_id", how="left")
    d = d.join(u.select("user_id", "product_id", "is_rep"), on=["user_id", "product_id"], how="left")
    if cut != P.TEST_CUT:
        tv = P.week_target(cut).with_columns(pl.lit(1, pl.Int8).alias("y"))
        d = d.join(tv, on=["user_id", "product_id"], how="left").with_columns(pl.col("y").fill_null(0))
    return d.sort("user_id", "rrf_r")


FEATS = None


def fit(tr):
    global FEATS
    FEATS = [c for c in tr.columns if c not in ("user_id", "product_id", "y")]
    pos_u = tr.filter(pl.col("y") == 1)["user_id"].unique()
    t = tr.filter(pl.col("user_id").is_in(pos_u.implode()))
    g = t.group_by("user_id", maintain_order=True).len()["len"].to_numpy()
    prm = dict(objective="lambdarank", learning_rate=0.03, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.8,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, lambdarank_truncation_level=40, lambdarank_norm=False,
               num_threads=16, verbose=-1, seed=0)
    return lgb.train(prm, lgb.Dataset(t.select(FEATS).to_numpy().astype(np.float32), t["y"].to_numpy(), group=g), 400)


def score(m, d):
    return d.with_columns(pl.Series("st", m.predict(d.select(FEATS).to_numpy().astype(np.float32), num_threads=16)))


def recall(d, col, ntot):
    top = d.sort(["user_id", col], descending=[False, True]).group_by("user_id", maintain_order=True).head(30)
    return top["y"].sum() / ntot


if __name__ == "__main__":
    t0 = time.time()
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        tr = pl.concat([frame(71), frame(78)])
        m = fit(tr)
        d = score(m, frame(85))
        alpha = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
        d = d.with_columns((alpha * (1.0 / (20 + pl.col("st").rank("ordinal", descending=True).over("user_id")))
                            + (1 - alpha) * (1.0 / (20 + pl.col("rrf_r")))).alias("s"))
        print("Tersimpan", L.write_sub(d.select("user_id", "product_id", "s"), sys.argv[2]))
        sys.exit()
    F = {c: frame(c) for c in (71, 78)}
    N = {c: P.week_target(c).height for c in (71, 78)}
    print(f"muat {time.time() - t0:.0f}s | baris 71 {F[71].height:,} 78 {F[78].height:,} | "
          f"cakupan kandidat 71 {F[71]['y'].sum() / N[71]:.4f} 78 {F[78]['y'].sum() / N[78]:.4f}", flush=True)
    for a, b in ((71, 78), (78, 71)):
        m = fit(F[a])
        d = score(m, F[b]).with_columns(pl.col("st").rank("ordinal", descending=True).over("user_id").alias("st_r"))
        base = recall(d.with_columns((-pl.col("rrf_r")).alias("q")), "q", N[b])
        res = {"stacker": recall(d, "st", N[b])}
        for al in (0.3, 0.5, 0.7):
            d = d.with_columns((al / (20 + pl.col("st_r")) + (1 - al) / (20 + pl.col("rrf_r"))).alias("mix"))
            res[f"mix{al}"] = recall(d, "mix", N[b])
        imp = sorted(zip(FEATS, m.feature_importance("gain")), key=lambda kv: -kv[1])[:8]
        print(f"latih {a} -> uji {b}: FINAL7 {base:.4f} | " + " ".join(f"{k} {v:.4f} ({v - base:+.4f})" for k, v in res.items()), flush=True)
        print("   gain top:", ", ".join(k for k, _ in imp), flush=True)
