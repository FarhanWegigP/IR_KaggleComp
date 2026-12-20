"""v9: ganti MLP c1 dengan GBDT pada data & fitur yang SAMA (cache/v8_{cut} + v8x_{cut}).
Pakai: python v9_gbdt.py --obj binary|rank --tag g1 [--val 71,78] [--neg 0.2]
Prediksi disimpan dengan format v8p_{tag}_{cut}.parquet (top-300) supaya bisa langsung di-blend."""
import argparse, time
import numpy as np, polars as pl, xgboost as xgb
import v2_pipeline as P

ap = argparse.ArgumentParser()
ap.add_argument("--val", default="71,78"); ap.add_argument("--obj", default="binary"); ap.add_argument("--tag", default="g1")
ap.add_argument("--neg", type=float, default=0.2); ap.add_argument("--trees", type=int, default=1500); ap.add_argument("--pfx", default="v8")
ap.add_argument("--algo", default="xgb"); ap.add_argument("--depth", type=int, default=8); ap.add_argument("--dropf", default=""); ap.add_argument("--addf", default=""); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--lr", type=float, default=0.05); ap.add_argument("--mcw", type=float, default=20); ap.add_argument("--pairs", type=int, default=30)
ap.add_argument("--col", type=float, default=0.7); ap.add_argument("--ncut", type=int, default=5)
ap.add_argument("--cuts", default="")      # daftar cut latih sendiri; "daily" = semua hari 48..78; "stepK" = tiap K hari mundur dari v-7
a = ap.parse_args()
ALL = [48, 50, 53, 57, 60, 64, 67, 71, 74, 78]
if a.cuts == "daily":
    ALL = list(range(48, 79))
elif a.cuts and not a.cuts.startswith("step"):
    ALL = [int(c) for c in a.cuts.split(",")]


def load(cut):
    df = pl.read_parquet(P.CACHE / f"{a.pfx}_{cut}.parquet")
    x = pl.read_parquet(P.CACHE / f"{a.pfx}x_{cut}.parquet").with_columns(pl.col(pl.Float32).fill_nan(None))
    df = df.join(x, on=["user_id", "product_id"], how="left")      # GBDT menangani null sendiri
    for suf in [t for t in a.addf.split(",") if t]:
        df = df.join(pl.read_parquet(P.CACHE / f"{a.pfx}{suf}_{cut}.parquet").with_columns(pl.col(pl.Float32).fill_nan(None)),
                     on=["user_id", "product_id"], how="left")
    return df.sort("user_id", "product_id")


def train_cuts(v):
    pool = sorted(range(v - 7, 47, -int(a.cuts[4:]))) if a.cuts.startswith("step") else ALL
    return [c for c in pool if c + 7 <= v and (P.CACHE / f"{a.pfx}_{c}.parquet").exists() and (P.CACHE / f"{a.pfx}x_{c}.parquet").exists()
            and all((P.CACHE / f"{a.pfx}{t}_{c}.parquet").exists() for t in a.addf.split(",") if t)][-a.ncut:]


for v in [int(s) for s in a.val.split(",")]:
    t0 = time.time()
    tr = []
    for c in train_cuts(v):
        d = load(c)
        pos_u = d.filter(pl.col("y") == 1)["user_id"].unique()
        d = d.filter(pl.col("user_id").is_in(pos_u.implode()))
        d = d.filter((pl.col("y") == 1) | (pl.lit(np.random.default_rng(c + 1000 * a.seed).random(d.height)) < a.neg))
        tr.append(d.with_columns(pl.lit(c, pl.Int16).alias("cut")))
    tr = pl.concat(tr, how="diagonal_relaxed").sort("cut", "user_id")
    feats = [c for c in tr.columns if c not in ("user_id", "product_id", "y", "tday", "is_rep", "cut")
             and not any(c.startswith(d) for d in a.dropf.split(",") if d)]
    va = load(v)
    X, y = tr.select(feats).to_numpy().astype(np.float32), tr["y"].to_numpy()
    prm = dict(tree_method="hist", device="cuda", learning_rate=a.lr, max_depth=a.depth, min_child_weight=a.mcw, subsample=0.8,
               colsample_bytree=a.col, reg_lambda=5.0, max_bin=256, seed=a.seed)
    if a.algo == "cat":
        from catboost import CatBoost, Pool
        gid = (tr["cut"].cast(pl.Int64) * 10_000_000 + tr["user_id"].cast(pl.Int64)).to_numpy()
        loss = {"yeti": "YetiRank", "qsm": "QuerySoftMax", "binary": "Logloss", "pair": "YetiRankPairwise"}[a.obj]
        cp = dict(loss_function=loss, iterations=a.trees, learning_rate=0.08, depth=a.depth, task_type="GPU",
                  border_count=128, l2_leaf_reg=5, random_seed=a.seed, verbose=0)
        bst = CatBoost(cp)
        bst.fit(Pool(X, y, group_id=gid if loss != "Logloss" else None))
        s = bst.predict(va.select(feats).to_numpy().astype(np.float32))
        imp = dict(zip([f"f{i}" for i in range(len(feats))], bst.get_feature_importance(type="PredictionValuesChange")))
    elif a.algo == "lgb":
        import lightgbm as lgb
        g = tr.group_by(["cut", "user_id"], maintain_order=True).len()["len"].to_numpy()
        lp = dict(objective="lambdarank" if a.obj == "rank" else "binary", learning_rate=0.05, num_leaves=127, min_data_in_leaf=50,
                  feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, lambdarank_truncation_level=40,
                  lambdarank_norm=False, num_threads=16, verbose=-1)
        ds = lgb.Dataset(X, y, group=g if a.obj == "rank" else None)
        bst = lgb.train(lp, ds, a.trees)
        s = bst.predict(va.select(feats).to_numpy().astype(np.float32), num_threads=16)
        imp = dict(zip([f"f{i}" for i in range(len(feats))], bst.feature_importance("gain")))
    elif a.obj == "binary":
        prm.update(objective="binary:logistic", eval_metric="logloss")
        dtr = xgb.DMatrix(X, y)
    else:
        prm.update(objective="rank:ndcg", eval_metric="ndcg@30", lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=a.pairs)
        dtr = xgb.DMatrix(X, y)
        g = tr.group_by(["cut", "user_id"], maintain_order=True).len()["len"].to_numpy()
        dtr.set_group(g)
    if a.algo not in ("lgb", "cat"):
        bst = xgb.train(prm, dtr, a.trees)
        s = bst.predict(xgb.DMatrix(va.select(feats).to_numpy().astype(np.float32)))
        imp = bst.get_score(importance_type="gain")
    p = va.select("user_id", "product_id").with_columns(pl.Series("s", s, pl.Float32))
    p = p.with_columns(pl.col("s").rank("ordinal", descending=True).over("user_id").alias("r")).filter(pl.col("r") <= 300).drop("r")
    p.write_parquet(P.CACHE / f"v8p_{a.tag}_{v}.parquet")
    if v == P.TEST_CUT:
        print(f"[{a.tag}] cut {v}: latih {train_cuts(v)} | prediksi test disimpan [{time.time() - t0:.0f}s]", flush=True)
        continue
    T = P.week_target(v)
    hit = p.with_columns(pl.col("s").rank("ordinal", descending=True).over("user_id").alias("r")).filter(pl.col("r") <= 30) \
           .join(T, on=["user_id", "product_id"], how="semi").height
    top = sorted(imp.items(), key=lambda kv: -kv[1])[:8]
    print(f"[{a.tag}] cut {v}: latih {train_cuts(v)} | {len(feats)} fitur | {tr.height:,} baris | val {hit / T.height:.4f} [{time.time() - t0:.0f}s]", flush=True)
    print("   gain top:", ", ".join(f"{feats[int(k[1:])]}" for k, _ in top), flush=True)
