"""NWB (next-week-buy): transformer user-encoder yang dilatih LANGSUNG untuk tugas lomba:
dari riwayat sebelum hari t, tebak item yang DIBELI di [t, t+7).

- Arsitektur = SASRec (v3_sasrec), ditambah embedding kategori/brand di sisi item, diinisialisasi dari sas_{cut}.pt.
- Sampel latih: anchor t = cut-7-k*step (t+7 <= cut, tidak bocor), user yang membeli di [t, t+7) dan punya riwayat < t.
- Loss: softmax tersampel (positif vs N negatif acak seragam), satu baris per (sampel, item beli).
- Inferensi: riwayat < cut -> skor semua item. topk() = sumber kandidat; pair_feats() = fitur nwb_logp / nwb_gap / nwb_r.
Model di-cache ke cache/nwb_{cut}.pt.
"""
import gc
import math
import time

import numpy as np
import polars as pl
import torch
import torch.nn as nn

import v2_pipeline as P
import v3_sasrec as S

DEV = S.DEV
CFG = dict(maxlen=64, anchors=8, step=3, epochs=6, bs=512, nneg=8192, lr=1e-3, lr_init=5e-4, init_sas=True,
           extra_next=0.3)


class NWB(nn.Module):
    def __init__(self, n_items, n_cat, n_br, c):
        super().__init__()
        self.sas = S.SASRec(n_items, S.CFG)
        d = S.CFG["d"]
        self.cat = nn.Embedding(n_cat + 1, d, padding_idx=0)
        self.br = nn.Embedding(n_br + 1, d, padding_idx=0)
        nn.init.zeros_(self.cat.weight); nn.init.zeros_(self.br.weight)
        self.head = nn.Linear(d, d)
        nn.init.eye_(self.head.weight); nn.init.zeros_(self.head.bias)
        self.ibias = nn.Embedding(n_items + 1, 1)
        nn.init.zeros_(self.ibias.weight)
        self.register_buffer("icat", torch.zeros(n_items + 1, dtype=torch.long))
        self.register_buffer("ibr", torch.zeros(n_items + 1, dtype=torch.long))

    def item_vec(self, idx):
        return self.sas.item(idx) + self.cat(self.icat[idx]) + self.br(self.ibr[idx])

    def all_items(self):
        return self.item_vec(torch.arange(self.icat.shape[0], device=self.icat.device))

    def user(self, items, typ, gap):
        return self.head(self.sas(items, typ, gap)[:, -1])


def _vocab_and_hist(cut, maxlen):
    """Vocab sama dengan SASRec cut ini + riwayat per user (seluruhnya, day<cut) sebagai list."""
    vocab, _ = S.make_seqs(cut)
    ev, _ = P.load()
    IF = P.item_f()
    h = (ev.filter(pl.col("day") < cut).join(vocab, on="product_id")
           .with_columns((1 + pl.col("cart") + pl.col("buy") * 2).clip(1, 3).cast(pl.Int8).alias("t"))
           .sort(["user_id", "day", "t"]))
    iv = vocab.join(IF, on="product_id", how="left").sort("idx")
    cat = (iv["cat_id"].fill_null(-1) + 1).to_numpy()
    br = (iv["brand_id"].fill_null(-1) + 1).to_numpy()
    return vocab, h, np.concatenate([[0], cat]), np.concatenate([[0], br])


def _samples(h, users_days, maxlen):
    """users_days: DataFrame(user_id, t) -> (idx, typ, gapbucket) array (n, maxlen) riwayat < t, rata kanan."""
    x = (users_days.with_row_index("sid").join(h.select("user_id", "day", "idx", "t"), on="user_id")
           .filter(pl.col("day") < pl.col("t_right") if "t_right" in h.columns else pl.col("day") < pl.col("t")))
    return x


def build_train(cut, c=CFG):
    vocab, h, cat, br = _vocab_and_hist(cut, c["maxlen"])
    ev, _ = P.load()
    hh = h.select("user_id", "day", "idx", pl.col("t").alias("ty"))
    rows = []
    for k in range(c["anchors"]):
        t = cut - 7 - k * c["step"]
        tg = (ev.filter((pl.col("day") >= t) & (pl.col("day") < t + 7) & (pl.col("buy") == 1))
                .select("user_id", "product_id").unique().join(vocab, on="product_id").select("user_id", "idx"))
        rows.append(tg.with_columns(pl.lit(t, pl.Int16).alias("t")))
    tg = pl.concat(rows)
    samp = tg.select("user_id", "t").unique().sort(["user_id", "t"]).with_row_index("sid")
    seq = (samp.join(hh, on="user_id").filter(pl.col("day") < pl.col("t"))
               .sort(["sid", "day", "ty"])
               .group_by("sid", maintain_order=True)
               .agg(pl.col("idx").tail(c["maxlen"]), pl.col("ty").tail(c["maxlen"]),
                    (pl.col("t") - pl.col("day")).tail(c["maxlen"]).alias("g")))
    samp = samp.join(seq, on="sid", how="inner").sort("sid").drop("sid").with_row_index("sid")   # sid = posisi baris
    pos = tg.join(samp.select("sid", "user_id", "t"), on=["user_id", "t"]).select("sid", pl.col("idx").alias("pos"))
    return vocab, samp, pos, cat, br


def _arrays(samp, L):
    I = S._pad(samp["idx"], L, np.int32)
    T = S._pad(samp["ty"], L, np.int8)
    G = S._gap_bucket(S._pad(samp["g"], L, np.int16)).astype(np.int8)
    return I, T, G


@torch.enable_grad()
def train(cut, c=CFG, verbose=True):
    p = P.CACHE / f"nwb_{cut}.pt"
    t0 = time.time()
    vocab, samp, pos, cat, br = build_train(cut, c)
    V = vocab.height
    model = NWB(V, int(cat.max()), int(br.max()), c).to(DEV)
    model.icat.copy_(torch.from_numpy(cat).long()); model.ibr.copy_(torch.from_numpy(br).long())
    if p.exists():
        model.load_state_dict(torch.load(p, map_location=DEV))
        return model, vocab
    if c["init_sas"]:
        model.sas.load_state_dict(torch.load(P.CACHE / f"sas_{cut}.pt", map_location=DEV))
    L = c["maxlen"]
    I, T, G = (torch.from_numpy(a).to(DEV) for a in _arrays(samp, L))
    ps = torch.from_numpy(pos["sid"].to_numpy().astype(np.int64)).to(DEV)
    pi = torch.from_numpy(pos["pos"].to_numpy().astype(np.int64)).to(DEV)
    n = len(ps)
    if verbose:
        print(f"  nwb cut {cut}: {samp.height:,} sampel, {n:,} pasangan beli, vocab {V:,} ({time.time()-t0:.0f}s prep)", flush=True)
    params = [{"params": model.sas.parameters(), "lr": c["lr_init"]},
              {"params": [*model.cat.parameters(), *model.br.parameters(), *model.head.parameters(), *model.ibias.parameters()], "lr": c["lr"]}]
    opt = torch.optim.AdamW(params, weight_decay=0.01)
    steps = c["epochs"] * (n // c["bs"] + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[c["lr_init"], c["lr"]], total_steps=steps, pct_start=0.1)
    g = torch.Generator(device="cpu").manual_seed(P.SEED)
    for ep in range(c["epochs"]):
        model.train()
        perm = torch.randperm(n, generator=g).to(DEV)
        tot, nb = 0.0, 0
        for j in range(0, n, c["bs"]):
            b = perm[j:j + c["bs"]]
            sid, tgt = ps[b], pi[b]
            it, ty, gp = I[sid].long(), T[sid].long(), G[sid].long()
            keep = (it > 0).any(0)
            it, ty, gp = it[:, keep], ty[:, keep], gp[:, keep]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                u = model.user(it, ty, gp)
                pe = model.item_vec(tgt)
                neg = torch.randint(1, V + 1, (c["nneg"],), device=DEV)
                ne = model.item_vec(neg)
                lp = (u * pe).sum(-1, keepdim=True) + model.ibias(tgt)
                ln = u @ ne.T + model.ibias(neg).T
                ln = ln.masked_fill(neg[None, :] == tgt[:, None], -1e4)
                logits = torch.cat([lp, ln], 1).float()
                loss = nn.functional.cross_entropy(logits, torch.zeros(len(b), dtype=torch.long, device=DEV))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sched.last_epoch < steps - 1:
                sched.step()
            tot += loss.detach(); nb += 1
        if verbose:
            print(f"    nwb cut {cut} ep{ep} loss {float(tot)/nb:.4f} ({time.time()-t0:.0f}s)", flush=True)
    torch.save(model.state_dict(), p)
    del I, T, G; gc.collect(); torch.cuda.empty_cache()
    return model, vocab


@torch.no_grad()
def user_vecs(model, cut, users, c=CFG):
    model.eval()
    ev, _ = P.load()
    vocab, h, _, _ = _vocab_and_hist(cut, c["maxlen"])
    U = pl.DataFrame({"user_id": users.cast(pl.Int32).unique()})
    s = (h.join(U, on="user_id", how="semi").group_by("user_id", maintain_order=True)
           .agg(pl.col("idx").tail(c["maxlen"]), pl.col("t").alias("ty").tail(c["maxlen"]),
                (cut - pl.col("day")).tail(c["maxlen"]).alias("g")))
    I, T, G = _arrays(s, c["maxlen"])
    out = []
    for i in range(0, len(I), 2048):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model.user(torch.from_numpy(I[i:i + 2048]).long().to(DEV), torch.from_numpy(T[i:i + 2048]).long().to(DEV),
                                  torch.from_numpy(G[i:i + 2048]).long().to(DEV)).float())
    return s["user_id"], torch.cat(out)


class NwbSource:
    """Sumber kandidat + fitur pasangan, antarmuka sama dengan SasSource."""
    name = "nwb"

    def __init__(self, k=150):
        self.k = k
        self.cache = {}

    def _get(self, cut, users):
        if cut not in self.cache:
            model, vocab = train(cut)
            self.cache = {cut: (model, vocab, {})}
        model, vocab, uv = self.cache[cut]
        key = hash(tuple(np.sort(users.unique().to_numpy())))
        if key not in uv:
            uv[key] = user_vecs(model, cut, users)
        return model, vocab, uv[key]

    def release(self):
        self.cache = {}
        gc.collect(); torch.cuda.empty_cache()

    @torch.no_grad()
    def _all_scores(self, model, U):
        E = model.all_items().float()
        b = model.ibias.weight[:, 0].float()
        return E, b

    @torch.no_grad()
    def topk(self, cut, users):
        model, vocab, (uids, U) = self._get(cut, users)
        E, b = self._all_scores(model, U)
        ru, ri, rs = [], [], []
        for i in range(0, len(U), 1024):
            sc = U[i:i + 1024] @ E.T + b
            sc[:, 0] = -1e9
            v, ix = torch.topk(sc, self.k, dim=1)
            ru.append(np.repeat(uids[i:i + 1024].to_numpy(), self.k)); ri.append(ix.flatten().cpu().numpy()); rs.append(v.flatten().float().cpu().numpy())
        df = pl.DataFrame({"user_id": np.concatenate(ru).astype(np.int32), "idx": np.concatenate(ri).astype(np.int32),
                           "score": np.concatenate(rs).astype(np.float32)})
        return {self.name: df.join(vocab, on="idx").select("user_id", "product_id", "score")}

    @torch.no_grad()
    def pair_feats(self, cut, f):
        model, vocab, (uids, U) = self._get(cut, f["user_id"].unique())
        E, b = self._all_scores(model, U)
        urow = pl.DataFrame({"user_id": uids, "urow": np.arange(len(uids), dtype=np.int32)})
        x = f.select("user_id", "product_id").with_row_index("r").join(urow, on="user_id", how="left").join(vocab, on="product_id", how="left")
        xs = x.filter(x["urow"].is_not_null() & x["idx"].is_not_null())
        raw = np.full(f.height, np.nan, dtype=np.float32)
        ur = torch.from_numpy(xs["urow"].to_numpy()).long(); ir = torch.from_numpy(xs["idx"].to_numpy()).long()
        vals = []
        for i in range(0, len(ur), 4_000_000):
            a, ii = U[ur[i:i + 4_000_000].to(DEV)], ir[i:i + 4_000_000].to(DEV)
            vals.append(((a * E[ii]).sum(1) + b[ii]).cpu().numpy())
        if vals:
            raw[xs["r"].to_numpy()] = np.concatenate(vals)
        mx, lse = [], []
        for i in range(0, len(U), 1024):
            sc = U[i:i + 1024] @ E[1:].T + b[1:]
            mx.append(sc.max(1).values); lse.append(torch.logsumexp(sc, 1))
        um = pl.DataFrame({"user_id": uids, "m": torch.cat(mx).cpu().numpy(), "l": torch.cat(lse).cpu().numpy()})
        j = f.select("user_id").join(um, on="user_id", how="left", maintain_order="left")
        logp = (raw - j["l"].to_numpy()).astype(np.float32)
        r = (f.select("user_id").with_columns(pl.Series("v", logp)).select(
            pl.col("v").rank("min", descending=True).over("user_id").cast(pl.Float32))[:, 0].to_numpy())
        return {"nwb_logp": logp, "nwb_gap": (j["m"].to_numpy() - raw).astype(np.float32), "nwb_rk": r}


def probe(cut=78, ks=(30, 100, 150, 300)):
    """Recall sumber NWB saja di user val (satuan total) + explore + dibanding SAS."""
    tv = P.week_target(cut)
    users = tv["user_id"].unique()
    src = NwbSource(k=max(ks))
    top = src.topk(cut, users)["nwb"]
    ev, _ = P.load()
    seen = ev.filter(pl.col("day") < cut).select("user_id", "product_id").unique()
    tv = tv.join(seen.with_columns(pl.lit(1).alias("rep")), on=["user_id", "product_id"], how="left")
    top = top.with_columns(pl.col("score").rank("ordinal", descending=True).over("user_id").alias("r"))
    for k in ks:
        h = tv.join(top.filter(pl.col("r") <= k), on=["user_id", "product_id"], how="semi")
        print(f"  nwb cut {cut} @{k}: recall {h.height/tv.height:.4f} | explore {h['rep'].is_null().sum()/tv.height:.4f}", flush=True)
    return top


if __name__ == "__main__":
    import sys
    for c in [int(x) for x in sys.argv[1:]] or [78]:
        train(c)
        if c != P.TEST_CUT:
            probe(c)
