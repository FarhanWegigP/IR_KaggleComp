"""User-kNN di ruang vektor user SASRec ("tetangga yang mirip membeli apa minggu ini").
Terinspirasi TIFU-KNN (Hu dkk., SIGIR 2020, DOI: 10.1145/3397271.3401066).

Pool tetangga = user yang MEMBELI di [cut-7, cut). Untuk tiap user target: top-K tetangga (cosine),
skor item = sum(sim * bobot_beli). Menghasilkan:
  - sumber kandidat 'knn' (top-N per user)
  - fitur untuk semua kandidat: knn_score (penuh), knn_n (#tetangga yang membeli), knn_rel
"""
import numpy as np
import polars as pl
import torch
import v2_pipeline as P
import v3_sasrec as S

DEV = S.DEV


class KnnSource:
    def __init__(self, sas: "S.SasSource", k=500, n=50, days=7):
        self.sas, self.k, self.n, self.days = sas, k, n, days
        self._cache = {}

    @torch.no_grad()
    def _scores(self, cut, users):
        key = (cut, hash(tuple(np.sort(users.unique().to_numpy()))))
        if key in self._cache:
            return self._cache[key]
        ev, _ = P.load()
        model, vocab, (uids, U) = self.sas._get(cut, users)
        buys = (ev.filter((pl.col("day") >= cut - self.days) & (pl.col("day") < cut) & (pl.col("buy") == 1))
                  .select("user_id", "product_id", (1.0 / (1 + (cut - 1 - pl.col("day")) / 3.0)).alias("bw"))
                  .group_by("user_id", "product_id").agg(pl.col("bw").max()))
        pool = buys["user_id"].unique().sort()
        puids, PV = S.user_vecs(model, self.sas.cache[cut][2], pool)
        Un = torch.nn.functional.normalize(U, dim=1)
        Pn = torch.nn.functional.normalize(PV, dim=1)
        pu = torch.from_numpy(puids.to_numpy().astype(np.int64)).to(DEV)
        tu = torch.from_numpy(uids.to_numpy().astype(np.int64)).to(DEV)
        rows_u, rows_n, rows_s = [], [], []
        for i in range(0, len(Un), 2048):
            sim = Un[i:i + 2048] @ Pn.T
            sim[tu[i:i + 2048, None] == pu[None, :]] = -1.0          # jangan jadikan diri sendiri tetangga
            v, ix = torch.topk(sim, self.k, dim=1)
            rows_u.append(np.repeat(uids[i:i + 2048].to_numpy(), self.k))
            rows_n.append(puids.to_numpy()[ix.flatten().cpu().numpy()])
            rows_s.append(v.flatten().float().cpu().numpy())
        nb = pl.DataFrame({"user_id": np.concatenate(rows_u).astype(np.int32),
                           "nbr": np.concatenate(rows_n).astype(np.int32),
                           "sim": np.clip(np.concatenate(rows_s), 0, None).astype(np.float32)})
        ssum = nb.group_by("user_id").agg(pl.col("sim").sum().alias("ssum"))
        sc = (nb.join(buys.rename({"user_id": "nbr"}), on="nbr")
                .group_by("user_id", "product_id")
                .agg((pl.col("sim") * pl.col("bw")).sum().alias("knn_score"),
                     pl.len().cast(pl.Int16).alias("knn_n"))
                .join(ssum, on="user_id")
                # skala stabil: dibagi total kemiripan tetangga (tidak bergeser dengan ukuran pool / regime)
                .with_columns((pl.col("knn_score") / pl.col("ssum") * 1e3).cast(pl.Float32).alias("knn_score"))
                .drop("ssum"))
        sc = sc.with_columns((pl.col("knn_score") / pl.col("knn_score").max().over("user_id")).cast(pl.Float32).alias("knn_rel"))
        self._cache = {key: sc}
        return sc

    def release(self):
        self._cache = {}
        self.sas.release()

    def topk(self, cut, users):
        sc = self._scores(cut, users)
        top = (sc.sort(["knn_score", "product_id"], descending=[True, False])
                 .group_by("user_id", maintain_order=True).head(self.n)
                 .select("user_id", "product_id", pl.col("knn_score").alias("score")))
        return {"knn": top}

    def pair_feats(self, cut, f):
        sc = self._scores(cut, f["user_id"].unique())
        j = f.select("user_id", "product_id").join(sc, on=["user_id", "product_id"], how="left", maintain_order="left")
        return {"knn_score": j["knn_score"].to_numpy(), "knn_n": j["knn_n"].to_numpy(), "knn_rel": j["knn_rel"].to_numpy()}


class MultiExt:
    """Gabungan beberapa sumber eksternal (SasSource, KnnSource, ...)."""
    def __init__(self, *exts):
        self.exts = exts

    def release(self):
        for e in self.exts:
            if hasattr(e, "release"):
                e.release()

    def topk(self, cut, users):
        out = {}
        for e in self.exts:
            out.update(e.topk(cut, users))
        return out

    def pair_feats(self, cut, f):
        out = {}
        for e in self.exts:
            if hasattr(e, "pair_feats"):
                out.update(e.pair_feats(cut, f))
            elif hasattr(e, "score_pairs"):
                logp, gap = e.score_pairs(cut, f)
                out.update({"sas_logp": logp, "sas_gap": gap})
        return out
