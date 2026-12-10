"""Bandingkan dua (atau lebih) prediksi validasi dengan bootstrap berpasangan per user. Sesi bb. Ringan RAM, CPU.

Spesifikasi prediksi (pakai {cut} sebagai placeholder):
  "cache/v3_pred_{cut}.parquet:s_xgb"                      satu file, kolom skor (lebih besar = lebih baik)
  "cache/phase0_pred_{cut}.parquet:s_lgb+cache/v3_pred_{cut}.parquet:s_blend"   blend RRF (1/rank), bobot sama
  "...:s_lgb@0.3+...:s_blend@0.7"                          blend RRF berbobot
Contoh:
  python bb_compare.py --a "cache/phase0_pred_{cut}.parquet:s_lgb" --b "cache/v3_pred_{cut}.parquet:s_xgb" --cuts 71,78
  python bb_compare.py --a SPEC --b SPEC --c SPEC ...     (semua dibandingkan dengan --a)
Keluaran: recall@30 per cut + rata-rata, selisih vs A dengan:
  - CI 90% bootstrap user (populasi penuh; 'seberapa yakin perbaikan ini nyata')
  - sd selisih di simulasi public-LB 20% (seberapa mungkin LB menunjukkan arah terbalik)
Hasil di-append ke output/bb_compare.txt
"""
import argparse
import os
import threading
import time
import numpy as np
import polars as pl
import psutil

ap = argparse.ArgumentParser()
for k in "abcdef":
    ap.add_argument(f"--{k}")
ap.add_argument("--cuts", default="71,78")
ap.add_argument("--nboot", type=int, default=2000)
ap.add_argument("--k", type=int, default=30)
ap.add_argument("--krrf", type=float, default=0.0, help="RRF: skor = w/(krrf + rank); 0 = 1/rank")
ap.add_argument("--minfree", type=float, default=0.8)
ap.add_argument("--n_test_users", type=int, default=13089)
a = ap.parse_args()
specs = {k.upper(): getattr(a, k) for k in "abcdef" if getattr(a, k)}
assert "A" in specs and len(specs) >= 2, "butuh --a dan minimal satu pembanding"


def watchdog():
    while True:
        if psutil.virtual_memory().available / 2**30 < a.minfree:
            print(f"!! WATCHDOG: RAM bebas < {a.minfree} GB, berhenti", flush=True)
            os._exit(3)
        time.sleep(2)


threading.Thread(target=watchdog, daemon=True).start()

EV = (pl.scan_parquet("data/event_part*.parquet")
        .with_columns((pl.col("event_time") - pl.lit(np.datetime64("2024-10-01"))).dt.total_days().cast(pl.Int16).alias("day"),
                      pl.col("user_id").cast(pl.Int32), pl.col("product_id").cast(pl.Int32))
        .select("day", "user_id", "product_id", "buy"))


def week_target(cut):
    t = EV.filter((pl.col("day") >= cut) & (pl.col("day") < cut + 7) & (pl.col("buy") == 1)).select("user_id", "product_id").unique()
    h = EV.filter(pl.col("day") < cut).select("user_id").unique()
    return t.join(h, on="user_id", how="semi").collect()


def topk(spec, cut):
    parts = []
    for i, p in enumerate(spec.split("+")):
        w = 1.0
        if "@" in p:
            p, w = p.rsplit("@", 1); w = float(w)
        f, col = p.format(cut=cut).rsplit(":", 1)
        d = (pl.scan_parquet(f).select("user_id", "product_id", col)
               .with_columns(pl.col(col).rank("ordinal", descending=True).over("user_id").alias("r"))
               .filter(pl.col("r") <= 300)   # RRF di luar rank 300 tak berpengaruh ke top-30
               .select("user_id", "product_id", (w / (a.krrf + pl.col("r").cast(pl.Float64))).alias(f"z{i}")).collect())
        parts.append(d)
    z = parts[0]
    for d in parts[1:]:
        z = z.join(d, on=["user_id", "product_id"], how="full", coalesce=True)
    z = z.with_columns(pl.sum_horizontal([c for c in z.columns if c.startswith("z")]).alias("z"))
    return z.select("user_id", "product_id", "z").sort("z", descending=True).group_by("user_id").head(a.k).select("user_id", "product_id")


log = open(os.path.join("output", "bb_compare.txt"), "a", encoding="utf-8")


def out(s=""):
    print(s, flush=True)
    log.write(s + "\n"); log.flush()


out(f"\n##### {time.strftime('%Y-%m-%d %H:%M')} | recall@{a.k} | cuts {a.cuts}")
for k, s in specs.items():
    out(f"  {k} = {s}")
rng = np.random.default_rng(0)
cuts = [int(c) for c in a.cuts.split(",")]
per = {}   # cut -> (t, {name: hits array}) per user
OVL = {}   # cut -> {name: overlap top-30 dengan A}
for c in cuts:
    tv = week_target(c)
    u = tv.group_by("user_id").len().rename({"len": "t"})
    tops = {}
    for k, s in specs.items():
        tops[k] = topk(s, c).join(tv.select("user_id").unique(), on="user_id", how="semi")
        h = tv.join(tops[k], on=["user_id", "product_id"], how="semi").group_by("user_id").len().rename({"len": k})
        u = u.join(h, on="user_id", how="left")
    # tumpang tindih top-30 vs A (rata-rata per user |A∩X|/30): makin kecil = makin beda = diversifikasi final
    OVL.setdefault(c, {})
    for k in specs:
        if k != "A":
            OVL[c][k] = tops[k].join(tops["A"], on=["user_id", "product_id"], how="semi").height / tops["A"].height
    del tops
    u = u.fill_null(0)
    per[c] = (u["t"].to_numpy().astype(np.int64), {k: u[k].to_numpy().astype(np.int64) for k in specs})

out(f"{'':6s}" + "".join(f"{k:>9s}" for k in specs) + "   | selisih vs A: titik [CI90 bootstrap] (sd public-20%, P(LB terbalik))")
boot_mean = {k: np.zeros(a.nboot) for k in specs}
for c in cuts:
    t, H = per[c]
    n = len(t)
    rec = {k: H[k].sum() / t.sum() for k in specs}
    # bootstrap penuh (resample user dengan pengembalian), indeks sama untuk semua spec = berpasangan
    br = {k: np.empty(a.nboot) for k in specs}
    for b0 in range(0, a.nboot, 100):   # batch 100 replikasi agar RAM kecil
        idx = rng.integers(0, n, size=(min(100, a.nboot - b0), n)).astype(np.int32)
        T = t[idx].sum(1)
        for k in specs:
            br[k][b0:b0 + len(idx)] = H[k][idx].sum(1) / T
        del idx
    for k in specs:
        boot_mean[k] += br[k] / len(cuts)
    # simulasi public 20% (tanpa pengembalian dari user val, ukuran 20% user test)
    m = min(int(0.2 * a.n_test_users), n)
    pub = np.stack([rng.choice(n, m, replace=False) for _ in range(500)]).astype(np.int32)
    Tp = t[pub].sum(1)
    line = f"cut {c:2d}" + "".join(f"{rec[k]:9.4f}" for k in specs) + "   |"
    for k in specs:
        if k == "A":
            continue
        d = br[k] - br["A"]
        dp = (H[k][pub].sum(1) - H["A"][pub].sum(1)) / Tp
        line += f" {k}: {rec[k]-rec['A']:+.4f} [{np.quantile(d,.05):+.4f},{np.quantile(d,.95):+.4f}] (sd {dp.std():.4f}, {np.mean(np.sign(dp) != np.sign(rec[k]-rec['A'])):.2f})"
    out(line)
if len(cuts) > 1:
    line = "rata2 " + "".join(f"{np.mean([per[c][1][k].sum()/per[c][0].sum() for c in cuts]):9.4f}" for k in specs) + "   |"
    for k in specs:
        if k == "A":
            continue
        d = boot_mean[k] - boot_mean["A"]
        pt = np.mean([(per[c][1][k].sum() - per[c][1]["A"].sum()) / per[c][0].sum() for c in cuts])
        line += f" {k}: {pt:+.4f} [{np.quantile(d,.05):+.4f},{np.quantile(d,.95):+.4f}] P(<=0) {np.mean(d<=0):.3f}"
    out(line)

out("Tumpang tindih top-30 dengan A (|A∩X|/30, rata-rata user): " + " | ".join(
    f"cut {c}: " + " ".join(f"{k} {v:.3f}" for k, v in OVL[c].items()) for c in cuts))

# ---- per segmen ukuran keranjang (uji H1: objektif vs micro-recall). Satuan: recall di dalam segmen,
# dan 'kontribusi' = selisih hit / total pembelian SEMUA user (jumlah antar segmen = selisih total).
out("\nPer segmen ukuran keranjang (recall dalam segmen | selisih vs A [CI90] | kontribusi ke total)")
SEG = [("1", lambda t: t == 1), ("2", lambda t: t == 2), ("3+", lambda t: t >= 3)]
for c in cuts:
    t, H = per[c]
    for name, f in SEG:
        mk = f(t)
        ts, n = t[mk], int(mk.sum())
        line = f"cut {c:2d} keranjang {name:>2s} (share {ts.sum()/t.sum():.3f}, {n} user):" + "".join(f" {k} {H[k][mk].sum()/ts.sum():.4f}" for k in specs) + " |"
        bd = {k: np.empty(a.nboot) for k in specs if k != "A"}
        for b0 in range(0, a.nboot, 100):
            idx = rng.integers(0, n, size=(min(100, a.nboot - b0), n)).astype(np.int32)
            T = ts[idx].sum(1)
            for k in bd:
                bd[k][b0:b0 + len(idx)] = (H[k][mk][idx].sum(1) - H["A"][mk][idx].sum(1)) / T
        for k in bd:
            pt = (H[k][mk].sum() - H["A"][mk].sum()) / ts.sum()
            line += f" {k} {pt:+.4f} [{np.quantile(bd[k],.05):+.4f},{np.quantile(bd[k],.95):+.4f}] ({(H[k][mk].sum()-H['A'][mk].sum())/t.sum():+.4f})"
        out(line)
out(f"  (RSS {psutil.Process().memory_info().rss/2**30:.2f} GB)")
log.close()
