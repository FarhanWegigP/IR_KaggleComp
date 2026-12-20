"""v3 runner: validasi di cut 71 & 78 dengan kandidat/fitur v3.

python v3_run.py [--models lgb,xgb] [--neg 0.15] [--tag v3] [--cuts 71,78]
"""
import argparse
import gc
import time
import numpy as np
import polars as pl
import lightgbm as lgb
import v2_pipeline as P
import v3_build as B

TRAIN_CUTS_V3 = {71: [50, 53, 57, 60, 64], 78: [57, 60, 64, 67, 71], 85: [64, 67, 71, 74, 78]}
# v3b: 3 cut terbaru (cut 50/53 tercemar mega-sale 15-17 Nov; 5 cut tidak lebih baik)
TRAIN_CUTS = {71: [57, 60, 64], 78: [64, 67, 71], 85: [71, 74, 78]}
EXCL = {"user_id", "product_id", "y", "cut"}


def feat_cols(df):
    return [c for c in df.columns if c not in EXCL and not c.startswith("s_")]


def fit_lgb(tr, feats, n_est=1000, lr=0.05, leaves=127, obj="lambdarank", seed=P.SEED, norm=True):
    grp = tr.group_by(["cut", "user_id"], maintain_order=True).len()["len"].to_numpy()
    params = dict(n_estimators=n_est, learning_rate=lr, num_leaves=leaves, min_child_samples=100,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=2.0,
                  random_state=seed, verbose=-1, n_jobs=-1, max_bin=255)
    X = tr.select(feats).to_numpy().astype(np.float32)
    if obj == "lambdarank":
        m = lgb.LGBMRanker(objective="lambdarank", lambdarank_truncation_level=P.TOP_N, lambdarank_norm=norm, **params)
        m.fit(X, tr["y"].to_numpy(), group=grp)
    else:
        m = lgb.LGBMClassifier(objective="binary", **params)
        m.fit(X, tr["y"].to_numpy())
    return m


def fit_xgb(tr, feats, n_est=1200, obj="rank:ndcg", seed=P.SEED):
    import xgboost as xgb
    X = tr.select(feats).to_numpy().astype(np.float32)
    if obj.startswith("rank"):
        qid = tr.select((pl.col("cut").cast(pl.Int64) * 10_000_000 + pl.col("user_id")).alias("q"))["q"].to_numpy()
        m = xgb.XGBRanker(objective=obj, lambdarank_num_pair_per_sample=8, lambdarank_pair_method="topk",
                          n_estimators=n_est, learning_rate=0.05, max_depth=8, min_child_weight=20, subsample=0.8,
                          colsample_bytree=0.6, tree_method="hist", device=__import__("os").environ.get("XGB_DEVICE", "cuda"), random_state=seed, max_bin=256)
        if "w" in tr.columns:   # v8 F2: bobot per grup (= bobot cut)
            gw = tr.select(pl.Series("q", qid), "w").group_by("q", maintain_order=True).agg(pl.col("w").first())["w"].to_numpy()
            m.fit(X, tr["y"].to_numpy(), qid=qid, sample_weight=gw)
        else:
            m.fit(X, tr["y"].to_numpy(), qid=qid)
    else:
        m = xgb.XGBClassifier(objective="binary:logistic", n_estimators=n_est, learning_rate=0.05, max_depth=8,
                              min_child_weight=20, subsample=0.8, colsample_bytree=0.6, tree_method="hist",
                              device=__import__("os").environ.get("XGB_DEVICE", "cuda"), random_state=seed, max_bin=256)
        m.fit(X, tr["y"].to_numpy(), sample_weight=tr["w"].to_numpy() if "w" in tr.columns else None)
    return m


def predict(m, df, feats, chunk=2_000_000):
    out = []
    for i in range(0, df.height, chunk):
        X = df.slice(i, chunk).select(feats).to_numpy().astype(np.float32)
        out.append(m.predict_proba(X)[:, 1] if hasattr(m, "predict_proba") else m.predict(X))
    return np.concatenate(out)


def recall_report(va, score, tv, label=""):
    top = va.select("user_id", "product_id", "is_repeat", score).sort(score, descending=True).group_by("user_id").head(P.TOP_N)
    h = tv.join(top, on=["user_id", "product_id"], how="inner")
    r = h.height / tv.height
    return r, (h["is_repeat"] == 1).sum() / tv.height, (h["is_repeat"] == 0).sum() / tv.height


def run(cuts, models, neg, tag, extra_fn=None):
    res = {}
    for vc in cuts:
        T = time.time()
        print(f"\n=== VAL CUT {vc} | train {TRAIN_CUTS[vc]} ===", flush=True)
        tr = pl.concat([B.train_part(c, neg, tag, extra_fn) for c in TRAIN_CUTS[vc]], how="diagonal_relaxed").sort(["cut", "user_id"])
        tv = P.week_target(vc)
        va = B.eval_frame(vc, tv["user_id"].unique(), tag, extra_fn)
        feats = feat_cols(tr)
        if extra_fn is not None and hasattr(extra_fn, "release"):
            extra_fn.release()          # VRAM bebas untuk XGB
        cr = tv.join(va.select("user_id", "product_id"), on=["user_id", "product_id"], how="semi").height / tv.height
        print(f"train {tr.height:,} baris ({tr['y'].sum():,} pos), {len(feats)} fitur | val {va.height:,} | cand recall {cr:.4f}", flush=True)
        scores = {}
        for mname in models:
            t = time.time()
            if mname == "lgb":
                m = fit_lgb(tr, feats)
            elif mname == "lgbbin":
                m = fit_lgb(tr, feats, obj="binary")
            elif mname == "xgb":
                m = fit_xgb(tr, feats)
            elif mname == "xgbbin":
                m = fit_xgb(tr, feats, obj="binary")
            elif mname == "xgbpair":
                m = fit_xgb(tr, feats, obj="rank:pairwise")
            va = va.with_columns(pl.Series(f"s_{mname}", predict(m, va, feats)))
            r, rr, re = recall_report(va, f"s_{mname}", tv)
            scores[mname] = r
            print(f"  {mname:8s} recall@30 {r:.4f}  (repeat {rr:.4f} | explore {re:.4f})  [{time.time()-t:.0f}s]", flush=True)
            if mname == "lgb":
                imp = sorted(zip(m.booster_.feature_importance("gain"), feats), reverse=True)
                tot = sum(g for g, _ in imp)
                print("  top fitur:", ", ".join(f"{n}({g/tot:.1%})" for g, n in imp[:25]))
                print("  fitur ~0 :", ", ".join(n for g, n in imp if g / tot < 0.0005))
            del m; gc.collect()
        if len(models) > 1:
            for mname in models:
                va = va.with_columns((pl.col(f"s_{mname}").rank("average").over("user_id") / pl.len().over("user_id")).alias(f"rn_{mname}"))
            va = va.with_columns(pl.mean_horizontal([pl.col(f"rn_{m}") for m in models]).alias("s_blend"))
            r, rr, re = recall_report(va, "s_blend", tv)
            scores["blend"] = r
            print(f"  blend    recall@30 {r:.4f}  (repeat {rr:.4f} | explore {re:.4f})")
        va.select("user_id", "product_id", *[c for c in va.columns if c.startswith("s_")]).write_parquet(P.CACHE / f"{tag}_pred_{vc}.parquet")
        res[vc] = scores
        print(f"  waktu cut {vc}: {time.time()-T:.0f}s", flush=True)
        del tr, va; gc.collect()
    print("\nRINGKASAN", tag)
    for vc, s in res.items():
        print(f"  cut {vc}: " + " | ".join(f"{k} {v:.4f}" for k, v in s.items()))
    ks = list(next(iter(res.values())))
    print("  rata2  : " + " | ".join(f"{k} {np.mean([res[c][k] for c in res]):.4f}" for k in ks))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="lgb")
    ap.add_argument("--neg", type=float, default=0.15)
    ap.add_argument("--tag", default="v3")
    ap.add_argument("--cuts", default="71,78")
    ap.add_argument("--sas", action="store_true")
    ap.add_argument("--knn", action="store_true")
    a = ap.parse_args()
    ext = None
    if a.sas or a.knn:
        import v3_sasrec
        ext = v3_sasrec.SasSource()
    if a.knn:
        import v3_knn
        ext = v3_knn.MultiExt(ext, v3_knn.KnnSource(ext))
    run([int(c) for c in a.cuts.split(",")], a.models.split(","), a.neg, a.tag, ext)
