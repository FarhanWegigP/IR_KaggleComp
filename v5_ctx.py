"""v5: fitur KONTEKS per user (dihitung atas daftar kandidat LENGKAP user itu), di atas kandidat & fitur v3k.

Masalah yang dipecahkan: cache v3k_train_* di-downsample (neg 0,15) SEBELUM fitur dihitung, jadi statistik per user
(peringkat dalam user, selisih ke maks user, softmax SAS atas kandidat) tidak bisa dihitung ulang dari cache itu tanpa
bias. Di sini kandidat lengkap dibangun ulang, fitur konteks dihitung, BARU negatif di-downsample dengan aturan acak
yang persis sama dengan v3_build.train_part (baris negatif yang terpilih identik dengan cache v3k).

python v5_ctx.py train [--cuts 57,60,64,67,71,74,78]   -> cache/v5c_train_{cut}_0.15.parquet
python v5_ctx.py eval                                    -> cache/v5c_tgt_71, v5c_tgt_78, v5c_test_85 (v3k + kolom cx_*)
python v5_ctx.py check --cuts 71                         -> cek baris v5c_train sama dengan v3k_train
"""
import argparse
import gc
import time
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import v2_pipeline as P

NEG = 0.15
PCT_COLS = ["sas_logp", "cv2_rel", "cv1_rel", "c2b_rel", "b2b_rel", "knn_score", "i_buy7", "i_buy1", "i_click3",
            "i_conv14", "i_trend7_28", "i_users7", "ui_wdecay", "uc_frac", "ub_frac", "price_ratio", "nsrc"]
NEED = list(dict.fromkeys(["user_id", "is_repeat"] + PCT_COLS))
T0 = time.time()


def log(*s):
    import psutil
    print(f"[{time.time()-T0:6.0f}s | RAM bebas {psutil.virtual_memory().available/2**30:.1f}G]", *s, flush=True)


def ctx_exprs():
    u = "user_id"
    ex = []
    for b in PCT_COLS:
        x = pl.col(b).cast(pl.Float64).fill_nan(None)
        ex.append((x.rank("average", descending=True).over(u) / x.count().over(u)).cast(pl.Float32).alias(f"cx_{b}_pct"))
    s = pl.col("sas_logp").cast(pl.Float64).fill_nan(None)
    m = s.max().over(u)
    lse = m + (s - m).exp().sum().over(u).log()
    ex += [
        (s - m).cast(pl.Float32).alias("cx_sas_dmax"),
        (s - lse).exp().cast(pl.Float32).alias("cx_sas_p"),                       # softmax SAS atas kandidat user
        ((s - s.mean().over(u)) / s.std().over(u)).cast(pl.Float32).alias("cx_sas_z"),
        (pl.col("i_buy7") / pl.col("i_buy7").max().over(u)).cast(pl.Float32).alias("cx_buy7_rmax"),
        (pl.col("cv2_rel") / pl.col("cv2_rel").max().over(u)).cast(pl.Float32).alias("cx_cv2_rmax"),
        pl.len().over(u).cast(pl.Int16).alias("cx_ncand"),
        pl.col("is_repeat").cast(pl.Int16).sum().over(u).cast(pl.Int16).alias("cx_nrep"),
    ]
    return ex


CX_COLS = [f"cx_{b}_pct" for b in PCT_COLS] + ["cx_sas_dmax", "cx_sas_p", "cx_sas_z", "cx_buy7_rmax", "cx_cv2_rmax", "cx_ncand", "cx_nrep"]


def build_train(cuts):
    import v3_build as B
    import v3_knn
    import v3_sasrec
    sas = v3_sasrec.SasSource()
    ext = v3_knn.MultiExt(sas, v3_knn.KnnSource(sas))
    for cut in cuts:
        p = P.CACHE / f"v5c_train_{cut}_{NEG}.parquet"
        if p.exists():
            log(f"cut {cut}: sudah ada, lewati"); continue
        t = time.time()
        users = P.week_target(cut)["user_id"].unique()
        extra = ext.topk(cut, users)
        c = B.label(cut, B.cands(cut, users, extra))
        c = c.filter(pl.col("y").max().over("user_id") == 1)
        # aturan acak IDENTIK dengan v3_build.train_part (frame & urutan sama -> negatif terpilih sama)
        c = c.with_columns(((pl.col("y") == 1) | (pl.int_range(pl.len()).shuffle(seed=P.SEED + cut) < pl.len() * NEG)).alias("_keep"))
        log(f"cut {cut}: kandidat lengkap {c.height:,} baris, {users.len():,} user target")
        f = B._apply_pairs(cut, B.features(cut, c), ext)
        assert "_keep" in f.columns and f.height == c.height
        del c; gc.collect()
        f = f.with_columns(ctx_exprs()).filter(pl.col("_keep")).drop("_keep").with_columns(pl.lit(cut, pl.Int16).alias("cut"))
        f.write_parquet(p)
        log(f"cut {cut}: tersimpan {p.name} {f.height:,} baris, {int(f['y'].sum()):,} pos ({time.time()-t:.0f}s)")
        del f; gc.collect()
        ext.release()


def build_eval():
    for src, dst in [("v3k_tgt_71", "v5c_tgt_71"), ("v3k_tgt_78", "v5c_tgt_78"), ("v3k_test_85", "v5c_test_85")]:
        p = P.CACHE / f"{dst}.parquet"
        if p.exists():
            log(f"{dst}: sudah ada, lewati"); continue
        path = P.CACHE / f"{src}.parquet"
        cx = pl.read_parquet(path, columns=NEED).with_columns(ctx_exprs()).select(CX_COLS)
        log(f"{dst}: konteks dihitung ({cx.height:,} baris)")
        pf = pq.ParquetFile(path)
        w, o = None, 0
        for b in pf.iter_batches(batch_size=500_000):
            k = b.num_rows
            t = pa.Table.from_batches([b])
            for c in CX_COLS:
                t = t.append_column(c, cx[c].slice(o, k).to_arrow())
            if w is None:
                w = pq.ParquetWriter(p, t.schema)
            w.write_table(t)
            o += k
        w.close()
        assert o == cx.height
        log(f"{dst}: tersimpan ({o:,} baris)")
        del cx; gc.collect()


def check(cuts):
    for cut in cuts:
        a = pl.read_parquet(P.CACHE / f"v3k_train_{cut}_{NEG}.parquet", columns=["user_id", "product_id", "y", "sas_logp", "i_buy7"])
        b = pl.read_parquet(P.CACHE / f"v5c_train_{cut}_{NEG}.parquet", columns=["user_id", "product_id", "y", "sas_logp", "i_buy7"] + CX_COLS)
        j = a.join(b, on=["user_id", "product_id"], how="inner", suffix="_b")
        print(f"cut {cut}: v3k {a.height:,} | v5c {b.height:,} | sama {j.height:,} | pos {a['y'].sum()} vs {b['y'].sum()} | "
              f"maks |sas beda| {(j['sas_logp'] - j['sas_logp_b']).abs().max():.2e} | maks |i_buy7 beda| {(j['i_buy7'] - j['i_buy7_b']).abs().max():.2e}")
        print(b.select(CX_COLS).describe().filter(pl.col("statistic").is_in(["null_count", "mean", "min", "max"])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "eval", "check"])
    ap.add_argument("--cuts", default="57,60,64,67,71,74,78")
    a = ap.parse_args()
    cuts = [int(c) for c in a.cuts.split(",")]
    {"train": lambda: build_train(cuts), "eval": build_eval, "check": lambda: check(cuts)}[a.mode]()
