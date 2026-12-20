"""v9: fitur v8x untuk cut harian tambahan memakai model SAS/NWB dari cut tersedia terakhir (mc <= cut, basi maks 3 hari).
Bebas bocor: model hanya melihat hari < mc <= cut, riwayat user hari < cut. EASE juga dari cut mc.
python v9_xstale.py 51,52,...        | python v9_xstale.py check 71   (pakai model 67 di cut 71, bandingkan dgn v8x_71)"""
import gc, os, sys, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"); os.environ.setdefault("NWB_BS", "512")
import numpy as np, polars as pl, scipy.sparse as sp, torch
import v2_pipeline as P, v4_ease, v3_sasrec as S, v6_feat
torch.cuda.set_per_process_memory_fraction(0.30)
HAVE = [50, 53, 57, 60, 64, 67, 71, 74, 78]


def sas_feats(cut, mc, keys):
    model, vocab, _ = S.train(mc)
    ev, _ = P.load(); c = S.CFG
    h = (ev.filter(pl.col("day") < cut).join(vocab, on="product_id")
           .with_columns((1 + pl.col("cart") + pl.col("buy") * 2).clip(1, 3).cast(pl.Int8).alias("t"), (cut - pl.col("day")).alias("g"))
           .sort(["user_id", "day", "t"]))
    seq = h.group_by("user_id", maintain_order=True).agg(*[pl.col(k).tail(c["maxlen"] + 1) for k in ("idx", "t", "g")])
    src = S.SasSource(); src.cache = {cut: (model, vocab, seq, {})}
    r = src.score_pairs(cut, keys); src.release()
    return r


class StaleEase(v4_ease.EaseSource):
    """EASE dari cut mc (npz sudah ada) dipakai untuk riwayat < cut. float16 supaya VRAM ~2 GB (fit ulang butuh ~7 GB)."""
    def __init__(self, mc):
        super().__init__(); self.mc = mc

    def _scores_iter(self, cut, users):
        if cut not in self._c:
            self._c[cut] = v4_ease.fit(self.mc)
        items, Bm = self._c[cut]
        ev, _ = P.load()
        uh = (ev.filter(pl.col("day") < cut).join(pl.DataFrame({"user_id": users.cast(pl.Int32).unique()}), on="user_id", how="semi")
                .join(items, on="product_id")
                .group_by("user_id", "j").agg(((1 + 2 * pl.col("cart") + 3 * pl.col("buy")) / (1 + (cut - pl.col("day")) / 7.0)).sum().alias("w")))
        uids = uh["user_id"].unique().sort()
        uh = uh.join(pl.DataFrame({"user_id": uids, "i": np.arange(len(uids), dtype=np.int32)}), on="user_id")
        X = sp.csr_matrix((uh["w"].to_numpy().astype(np.float32), (uh["i"].to_numpy(), uh["j"].to_numpy())), shape=(len(uids), items.height))
        Bt = torch.from_numpy(Bm.astype(np.float16)).to("cuda")
        for i in range(0, X.shape[0], 1024):
            yield uids[i:i + 1024], (torch.from_numpy(X[i:i + 1024].toarray()).to("cuda").half() @ Bt).float()
        del Bt


def build(cut, mc):
    t0 = time.time()
    keys = pl.read_parquet(P.CACHE / f"v8_{cut}.parquet", columns=["user_id", "product_id"])
    es = StaleEase(mc); e = es.pair_feats(cut, keys); es.release(); del es; gc.collect(); torch.cuda.empty_cache()
    lp, gap = sas_feats(cut, mc, keys); gc.collect(); torch.cuda.empty_cache()
    nw = v6_feat.pair_feats(cut, keys, model_cut=mc); gc.collect(); torch.cuda.empty_cache()
    f = keys.with_columns(*[pl.Series(k, v.astype(np.float32)) for k, v in e.items()], pl.Series("sas_logp", lp), pl.Series("sas_gap", gap))
    f = f.join(nw, on=["user_id", "product_id"], how="left")
    print(f"v8x {cut} (model {mc}): {f.height:,} baris | null sas {np.isnan(lp).mean():.3f} nwb {f['nwb_s'].is_nan().mean():.3f} [{time.time()-t0:.0f}s]", flush=True)
    return f


if sys.argv[1] == "check":
    cut = int(sys.argv[2]); f = build(cut, max(c for c in HAVE if c < cut))
    T = P.week_target(cut)
    for nm, d in (("basi", f), ("segar", pl.read_parquet(P.CACHE / f"v8x_{cut}.parquet"))):
        for c in ("ease_s", "sas_logp", "nwb_lp"):
            r = d.with_columns(pl.col(c).fill_nan(None).rank("ordinal", descending=True).over("user_id").alias("r")).filter(pl.col("r") <= 30)
            print(f"  {nm} {c}: recall30 {r.join(T, on=['user_id','product_id'], how='semi').height / T.height:.4f}", flush=True)
else:
    for cut in [int(x) for x in sys.argv[1].split(",")]:
        out = P.CACHE / f"v8x_{cut}.parquet"
        if not out.exists():
            build(cut, max(c for c in HAVE if c <= cut)).write_parquet(out)
