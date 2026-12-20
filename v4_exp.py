"""Jalankan satu eksperimen v4: validasi cut 71 & 78 (+ opsional submission test).

python v4_exp.py --exp NAME [--tag v4] [--models lgbnn,xgbbin] [--blocks b1,b2] [--drop prefix1,prefix2]
                 [--neg 0.15] [--train71 57,60,64 --train78 64,67,71 --train85 71,74,78] [--sub] [--seeds 1]
Keluaran:
  cache/v4p_{exp}_{m}_{cut}.parquet   skor per model (cut 71, 78, dan 85 kalau --sub)
  output/subs/{exp}_{m}.csv            submission per model (+ {exp}_blend kalau >1 model)
  output/v4_results.tsv                ringkasan
"""
import argparse
import gc
import time

import numpy as np
import polars as pl

import v2_pipeline as P
import v4_lib as L
import v4_blocks  # noqa: F401  (registrasi blok)

ap = argparse.ArgumentParser()
ap.add_argument("--exp", required=True)
ap.add_argument("--tag", default="v4")
ap.add_argument("--ext", default="sas")
ap.add_argument("--models", default="lgbnn")
ap.add_argument("--blocks", default="")
ap.add_argument("--drop", default="")
ap.add_argument("--neg", type=float, default=L.NEG)
ap.add_argument("--cuts", default="71,78")
ap.add_argument("--train71"); ap.add_argument("--train78"); ap.add_argument("--train85")
ap.add_argument("--sub", action="store_true")
ap.add_argument("--subonly", action="store_true")
ap.add_argument("--seeds", type=int, default=1)
ap.add_argument("--note", default="")
ap.add_argument("--cutdecay", type=float, default=0.0, help="v8 F2: bobot cut = exp(-a*(cut_terbaru-cut)/7)")
ap.add_argument("--daywt", type=float, default=0.0, help="v8 F2: bobot positif = exp(-b*hari_beli/6) (hanya xgbbin)")
a = ap.parse_args()

ext_kind = None if a.ext == "none" else a.ext
blocks = [b for b in a.blocks.split(",") if b]
drop = [d for d in a.drop.split(",") if d]
models = a.models.split(",")
tc = dict(L.TRAIN_CUTS)
for c in (71, 78, 85):
    v = getattr(a, f"train{c}")
    if v:
        tc[c] = [int(x) for x in v.split(",")]

cuts = [] if a.subonly else [int(c) for c in a.cuts.split(",")]
if a.sub or a.subonly:
    cuts.append(P.TEST_CUT)
res = {m: {} for m in models + (["blend"] if len(models) > 1 else [])}
T0 = time.time()
for cut in cuts:
    t = time.time()
    tr = L.add_blocks_train(L.train_frame(a.tag, tc[cut], a.neg, ext_kind), blocks)
    kind = "test" if cut == P.TEST_CUT else "tgt"
    va = L.add_blocks(L.eval_frame(a.tag, cut, ext_kind), blocks, kind, cut)
    L.release()
    if a.cutdecay or a.daywt:
        mc = tr["cut"].max()
        tr = tr.with_columns((-a.cutdecay * (mc - pl.col("cut")) / 7).exp().alias("w"))
        if a.daywt:
            evx, _ = P.load()
            td = pl.concat([evx.filter((pl.col("day") >= c) & (pl.col("day") < c + 7) & (pl.col("buy") == 1))
                              .group_by("user_id", "product_id").agg((pl.col("day").min() - c).alias("tday")).with_columns(pl.lit(c).alias("cut"))
                            for c in tr["cut"].unique().to_list()])
            tr = (tr.join(td.with_columns(pl.col("cut").cast(tr.schema["cut"])), on=["cut", "user_id", "product_id"], how="left")
                    .with_columns(pl.when(pl.col("y") == 1).then(pl.col("w") * (-a.daywt * pl.col("tday").fill_null(3) / 6).exp())
                                  .otherwise(pl.col("w")).alias("w")).drop("tday"))
        tr = tr.with_columns((pl.col("w") / pl.col("w").mean()).cast(pl.Float32))
    feats = [f for f in L.feat_cols(tr, drop) if f != "w"]
    tv = P.week_target(cut) if cut != P.TEST_CUT else None
    print(f"[{a.exp}] cut {cut} train {tc[cut]} {tr.height:,} baris / {int(tr['y'].sum()):,} pos | eval {va.height:,} | {len(feats)} fitur", flush=True)
    rn = []
    for m in models:
        tm = time.time()
        ps = []
        for s in range(a.seeds):
            mod = L.fit(m, tr, feats, seed=P.SEED + s)
            p = L.predict(mod, va, feats)
            ps.append(p)
            if m.startswith("lgb") and s == 0 and cut != P.TEST_CUT:
                imp = sorted(zip(mod.booster_.feature_importance("gain"), feats), reverse=True)
                tot = sum(g for g, _ in imp)
                print("   top fitur:", ", ".join(f"{n}({g/tot:.1%})" for g, n in imp[:20]), flush=True)
            del mod; gc.collect()
        if a.seeds > 1:   # rata-rata rank ternormalisasi antar seed
            z = va.select("user_id")
            ps = [z.with_columns(pl.Series("p", q)).select((pl.col("p").rank("average").over("user_id") / pl.len().over("user_id")))[:, 0].to_numpy() for q in ps]
        p = np.mean(ps, axis=0).astype(np.float32)
        L.save_pred(f"{a.exp}_{m}", cut, va, p)
        rn.append(va.select("user_id").with_columns(pl.Series("p", p)).select(
            (pl.col("p").rank("average").over("user_id") / pl.len().over("user_id")))[:, 0].to_numpy())
        if tv is not None:
            res[m][cut] = L.recall(va, p, tv)
            r = res[m][cut]
            print(f"   {m:8s} cut {cut}: recall {r[0]:.4f} (rep {r[1]:.4f} exp {r[2]:.4f}) [{time.time()-tm:.0f}s]", flush=True)
        else:
            print(f"   {m:8s} test: {L.write_sub(va.select('user_id','product_id').with_columns(pl.Series('s', p)), f'{a.exp}_{m}')} [{time.time()-tm:.0f}s]", flush=True)
    if len(models) > 1:
        pb = np.mean(rn, axis=0).astype(np.float32)
        L.save_pred(f"{a.exp}_blend", cut, va, pb)
        if tv is not None:
            res["blend"][cut] = L.recall(va, pb, tv)
            r = res["blend"][cut]
            print(f"   blend    cut {cut}: recall {r[0]:.4f} (rep {r[1]:.4f} exp {r[2]:.4f})", flush=True)
        else:
            print(f"   blend    test: {L.write_sub(va.select('user_id','product_id').with_columns(pl.Series('s', pb)), f'{a.exp}_blend')}", flush=True)
    print(f"   waktu cut {cut}: {time.time()-t:.0f}s", flush=True)
    del tr, va; gc.collect()

if not a.subonly:
    print(f"\nRINGKASAN {a.exp} ({time.time()-T0:.0f}s)")
    for m, r in res.items():
        if r:
            avg = L.log_result(f"{a.exp}_{m}", r, a.note)
            print(f"  {m:8s} " + " | ".join(f"{c}: {v[0]:.4f}" for c, v in r.items()) + f" | rata2 {avg:.4f}")
