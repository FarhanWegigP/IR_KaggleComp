"""Uji offline user-kNN sebelum dibangun (permintaan sesi 1e). Sesi bb, CPU saja, read-only.

Pertanyaan: dari pembelian explore minggu cut, berapa yang dibeli >=1 dari k tetangga terdekat (dalam 7 hari terakhir),
dan apakah daftar kNN mengalahkan 'terlaris global' pada UKURAN DAFTAR YANG SAMA? Berapa yang BARU (tidak di kandidat v3)?
Dua ruang tetangga:
  sas  : vektor user SASRec (cache/sas_{cut}.pt, dihitung di CPU, identik dengan v3_sasrec.user_vecs)
  hist : vektor frekuensi item ber-decay (ala TIFU-KNN, Hu et al. SIGIR 2020, DOI 10.1145/3397271.3401066), cosine
Pool tetangga = user yang membeli di [cut-7, cut).
python bb_knn_probe.py --cut 78 --k 50
Output: output/bb_knn_probe.txt (append)
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""      # paksa CPU, GPU tetap untuk sesi utama
import argparse
import threading
import time
import numpy as np
import polars as pl
import psutil
import scipy.sparse as sp
import torch
import v3_sasrec as S

ap = argparse.ArgumentParser()
ap.add_argument("--cut", type=int, default=78)
ap.add_argument("--k", type=int, default=500)
ap.add_argument("--minfree", type=float, default=1.0)
a = ap.parse_args()
cut, K = a.cut, a.k
torch.set_num_threads(4)


def _wd():
    while True:
        if psutil.virtual_memory().available / 2**30 < a.minfree:
            print("!! watchdog: RAM bebas < %.1f GB, berhenti" % a.minfree, flush=True); os._exit(3)
        time.sleep(2)


threading.Thread(target=_wd, daemon=True).start()
log = open("output/bb_knn_probe.txt", "a", encoding="utf-8")


def out(s=""):
    print(s, flush=True); log.write(s + "\n"); log.flush()


T0 = time.time()
EV = (pl.scan_parquet("data/event_part*.parquet")
        .with_columns((pl.col("event_time") - pl.lit(np.datetime64("2024-10-01"))).dt.total_days().cast(pl.Int16).alias("day"),
                      pl.col("user_id").cast(pl.Int32), pl.col("product_id").cast(pl.Int32))
        .select("day", "user_id", "product_id", "click", "cart", "buy"))
H = EV.filter(pl.col("day") < cut)

# ---- target & pool
tv = (EV.filter((pl.col("day") >= cut) & (pl.col("day") < cut + 7) & (pl.col("buy") == 1)).select("user_id", "product_id").unique()
        .join(H.select("user_id").unique(), on="user_id", how="semi").collect())
rep = H.select("user_id", "product_id").unique().join(tv.lazy(), on=["user_id", "product_id"], how="semi").collect()
tv = tv.join(rep.with_columns(pl.lit(1, pl.Int8).alias("rep")), on=["user_id", "product_id"], how="left").with_columns(pl.col("rep").fill_null(0))
N = tv.height
incand = (pl.scan_parquet(f"cache/v3_tgt_{cut}.parquet").select("user_id", "product_id")
            .join(tv.lazy(), on=["user_id", "product_id"], how="semi").collect().with_columns(pl.lit(1, pl.Int8).alias("inc")))
tv = tv.join(incand, on=["user_id", "product_id"], how="left").with_columns(pl.col("inc").fill_null(0))
pb = H.filter((pl.col("day") >= cut - 7) & (pl.col("buy") == 1)).select("user_id", "product_id").unique().collect()
qu = tv["user_id"].unique().sort()
pu = pb["user_id"].unique().sort()
allu = pl.concat([qu, pu]).unique().sort()
out(f"\n##### cut {cut}, k={K} | {N:,} pembelian, {qu.len():,} user query, pool {pu.len():,} pembeli 7 hari | explore {1-tv['rep'].mean():.3f}"
    f" | explore di luar kandidat v3 {tv.filter((pl.col('rep')==0)&(pl.col('inc')==0)).height/N:.4f}")

# ---- vektor SAS (CPU)
vocab = (H.group_by("product_id").len().filter(pl.col("len") >= S.CFG["min_cnt"]).select("product_id").sort("product_id")
           .with_row_index("idx", offset=1).with_columns(pl.col("idx").cast(pl.Int32)).collect())
hs = (H.join(allu.to_frame().lazy(), on="user_id", how="semi").join(vocab.lazy(), on="product_id")
        .with_columns((1 + pl.col("cart") + pl.col("buy") * 2).clip(1, 3).cast(pl.Int8).alias("t"), (cut - pl.col("day")).alias("g"))
        .sort(["user_id", "day", "t"]).collect())
L = S.CFG["maxlen"]
seq = hs.group_by("user_id", maintain_order=True).agg(pl.col("idx").tail(L + 1), pl.col("t").tail(L + 1), pl.col("g").tail(L + 1))
del hs
model = S.SASRec(vocab.height, S.CFG)
model.load_state_dict(torch.load(f"cache/sas_{cut}.pt", map_location="cpu"))
with torch.no_grad():
    uids, UV = S.user_vecs(model, seq, allu)
UV = torch.nn.functional.normalize(UV.float(), dim=1).numpy()
sas_row = dict(zip(uids.to_list(), range(len(uids))))
out(f"  SAS vektor: {UV.shape} ({time.time()-T0:.0f}s)")

# ---- vektor riwayat ber-decay (ala TIFU-KNN)
hh = (H.join(allu.to_frame().lazy(), on="user_id", how="semi")
        .group_by("user_id", "product_id").agg((np.e ** (-(cut - pl.col("day")).cast(pl.Float32) / 14.0) *
                                                 (1 + pl.col("cart") + 2 * pl.col("buy"))).sum().alias("w")).collect())
items = pl.concat([hh["product_id"], pb["product_id"]]).unique().sort()
imap = pl.DataFrame({"product_id": items, "ii": np.arange(items.len(), dtype=np.int32)})
umap = pl.DataFrame({"user_id": allu, "ui": np.arange(allu.len(), dtype=np.int32)})
hh = hh.join(imap, on="product_id").join(umap, on="user_id")
HV = sp.csr_matrix((hh["w"].to_numpy(), (hh["ui"].to_numpy(), hh["ii"].to_numpy())), shape=(allu.len(), items.len()), dtype=np.float32)
nrm = np.sqrt(HV.multiply(HV).sum(1)).A1; nrm[nrm == 0] = 1
HV = sp.diags(1 / nrm) @ HV
del hh

# pool purchase matrix B (pool x items)
pbi = pb.join(imap, on="product_id").join(pl.DataFrame({"user_id": pu, "pi": np.arange(pu.len(), dtype=np.int32)}), on="user_id")
B = sp.csr_matrix((np.ones(pbi.height, np.float32), (pbi["pi"].to_numpy(), pbi["ii"].to_numpy())), shape=(pu.len(), items.len()))
q_ui = umap.join(qu.to_frame(), on="user_id", how="semi").sort("user_id")["ui"].to_numpy()
p_ui = umap.join(pu.to_frame(), on="user_id", how="semi").sort("user_id")["ui"].to_numpy()
qu_l, pu_arr = qu.to_numpy(), pu.to_numpy()


def knn_scores(sim_fn, name):
    rows, cols, vals = [], [], []
    for i in range(0, len(qu_l), 1000):
        sim = sim_fn(i, i + 1000)                                  # (b, pool) dense float32
        self_mask = qu_l[i:i + 1000][:, None] == pu_arr[None, :]
        sim[self_mask] = -1
        idx = np.argpartition(-sim, K, axis=1)[:, :K]
        sv = np.take_along_axis(sim, idx, 1)
        rows.append(np.repeat(np.arange(i, i + len(sim)), K)); cols.append(idx.ravel()); vals.append(np.clip(sv.ravel(), 0, None))
    Wk = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(qu_l), len(pu_arr)))
    Sc = (Wk @ B).tocoo()
    df = (pl.DataFrame({"user_id": qu_l[Sc.row], "ii": Sc.col.astype(np.int32), "s": Sc.data})
            .join(imap, on="ii").select("user_id", "product_id", "s").filter(pl.col("s") > 0)
            .with_columns(pl.col("s").rank("ordinal", descending=True).over("user_id").alias("r")))
    return df


def sas_sim(i, j):
    q = UV[[sas_row.get(u, 0) for u in qu_l[i:j]]]
    p = UV[[sas_row.get(u, 0) for u in pu_arr]]
    return q @ p.T


def hist_sim(i, j):
    return (HV[q_ui[i:j]] @ HV[p_ui].T).toarray().astype(np.float32)


gp = (pb.group_by("product_id").len().sort(["len", "product_id"], descending=[True, False])
        .with_row_index("r", 1).select("product_id", "r"))
ex = tv.filter(pl.col("rep") == 0)
exn = ex.filter(pl.col("inc") == 0)
out(f"  {'daftar':14s} {'len/user':>8s} | explore recall (satuan total) @30 @100 @300 @semua | BARU (di luar kand. v3) @30 @100 @300 @semua | %item juga gp-top300 (@100)")
gpl = qu.to_frame().join(gp, how="cross")
for name, df in [("gp(global)", gpl)] + [(n, knn_scores(f, n)) for n, f in [("knn-sas", sas_sim), ("knn-hist", hist_sim)]]:
    ln = df.group_by("user_id").len()["len"].mean() if name != "gp(global)" else float("nan")
    r1 = [ex.join(df.filter(pl.col("r") <= kk), on=["user_id", "product_id"], how="semi").height / N for kk in [30, 100, 300, 10**9]]
    r2 = [exn.join(df.filter(pl.col("r") <= kk), on=["user_id", "product_id"], how="semi").height / N for kk in [30, 100, 300, 10**9]]
    top100 = df.filter(pl.col("r") <= 100)
    ov = top100.join(gp.filter(pl.col("r") <= 300), on="product_id", how="semi").height / max(top100.height, 1)
    out(f"  {name:14s} {ln:8.1f} | " + " ".join(f"{x:.4f}" for x in r1) + " | " + " ".join(f"{x:.4f}" for x in r2) + f" | {ov:.3f}")
    if name == "knn-sas":
        dsas = df
    if name == "knn-hist":
        dh = df
# overlap/union kedua kNN
u2 = pl.concat([dsas.filter(pl.col("r") <= 150).select("user_id", "product_id"), dh.filter(pl.col("r") <= 150).select("user_id", "product_id")]).unique()
out(f"  union sas@150+hist@150: {u2.height/qu.len():.1f}/user | explore {ex.join(u2, on=['user_id','product_id'], how='semi').height/N:.4f}"
    f" | BARU {exn.join(u2, on=['user_id','product_id'], how='semi').height/N:.4f}")
ov2 = dsas.filter(pl.col("r") <= 150).join(dh.filter(pl.col("r") <= 150), on=["user_id", "product_id"], how="semi").height / max(dsas.filter(pl.col("r") <= 150).height, 1)
out(f"  tumpang tindih sas@150 vs hist@150: {ov2:.3f} dari item sas")
out(f"  (RSS {psutil.Process().memory_info().rss/2**30:.2f} GB, {time.time()-T0:.0f}s)")
log.close()
