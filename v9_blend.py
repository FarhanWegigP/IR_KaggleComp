"""v9: uji varian blend terhadap FINAL6 (delta + CI90 bootstrap per user, cut 71 & 78).
Pakai: python v9_blend.py "nama:spec;spec" ...   spec = file@bobot (file tanpa _{cut}.parquet, kolom s)
       awalan '-' pada spec = buang komponen FINAL6 bernama itu (c1, w1, mens, ...)
Contoh: python v9_blend.py "bce16:v8p_x_bcelw@16" "c1->bce:-c1;v8p_x_bcelw@16"
"""
import os, sys, numpy as np, polars as pl
import v2_pipeline as P, v4_lib as L

S = lambda c, n, col="s", w=1: (f"cache/{n}_{c}.parquet", col, w)


def final6(cut):
    ens = L.rrf([S(cut, f"v6p_{m}") for m in os.environ.get("NWBM", "h11,g12,g5,g4a").split(",")], k=20)
    return {"v1": S(cut, "phase0_pred", "s_lgb", 3), "e1b": S(cut, "v4p_e1_xgbbin"), "e1x": S(cut, "v4p_e1_xgb"),
            "e3b": S(cut, "v4p_e3_xgbbin"), "e3x": S(cut, "v4p_e3_xgb"), "e5": S(cut, "v4p_e5_lgbnn"), "nwb": (ens, "s", 2),
            "f2c": S(cut, "v4p_v8f2c_xgbbin", w=2), "h1x": S(cut, "v4p_h1_xgb", w=2), "mens": S(cut, "v8p_mens", w=8),
            "c1": S(cut, "v8p_c1ens", w=16), "w1": S(cut, "v8p_w1ens", w=16)}


def hits(tv, specs):
    sc = L.rrf(specs, k=int(os.environ.get("RRFK", 20)))
    top = sc.sort(["s", "product_id"], descending=[True, False]).group_by("user_id", maintain_order=True).head(30)
    return (tv.join(top.select("user_id", "product_id", pl.lit(1).alias("hit")), on=["user_id", "product_id"], how="left")
              .group_by("user_id").agg(pl.len().alias("n"), pl.col("hit").sum().alias("h")).sort("user_id"))


import os
F7 = "-w1;v8p_wbens@16;v8p_g1@6;v8p_g2@6;v8p_x_ranklw@8"
BASE = os.environ.get("BASE", "F7")      # "F6" = FINAL6 murni, "F7" = FINAL7, atau spec sendiri


def apply(d, spec, cut):
    d = dict(d)
    for s in spec.split(";"):
        if not s:
            continue
        if s.startswith("-"):
            d.pop(s[1:])
        elif s.startswith("="):
            d = {}
        else:
            f, w = s.split("@"); d[f] = S(cut, f, w=float(w))
    return d


rng = np.random.default_rng(0)
cfgs = [a.split(":", 1) for a in sys.argv[1:]]
res = {}
CUTS = [int(c) for c in os.environ.get('CUTS', '71,78').split(',')]
for cut in CUTS:
    tv = P.week_target(cut).select("user_id", "product_id")
    base = final6(cut)
    if BASE != "F6":
        base = apply(base, F7 if BASE == "F7" else BASE, cut)
    bh = hits(tv, list(base.values())); n = bh["n"].to_numpy()
    res.setdefault("BASE " + BASE, {})[cut] = (bh["h"].sum() / n.sum(), 0, 0, 0)
    for name, spec in cfgs:
        d = apply(base, spec, cut)
        x = hits(tv, list(d.values())); dd = x["h"].to_numpy() - bh["h"].to_numpy()
        bs = [dd[i].sum() / n[i].sum() for i in (rng.integers(0, len(n), len(n)) for _ in range(500))]
        res.setdefault(name, {})[cut] = (x["h"].sum() / n.sum(), dd.sum() / n.sum(), np.percentile(bs, 5), np.percentile(bs, 95))
        print(cut, name, f"{res[name][cut][0]:.4f}", flush=True)
print("\nRINGKASAN (delta vs BASE, CI90)")
for k, v in res.items():
    print(f"{k:28s} " + " | ".join(f"{c} {v[c][0]:.4f} ({v[c][1]:+.4f} [{v[c][2]:+.4f},{v[c][3]:+.4f}])" for c in CUTS) + f" | rata2 {np.mean([v[c][0] for c in CUTS]):.4f}")
