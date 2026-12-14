"""SASRec (Kang & McAuley, 2018, ICDM, DOI: 10.1109/ICDM.2018.00035) untuk sumber kandidat + fitur.

Per cut: latih dari urutan event semua user (day < cut), lalu
  - topk(users)        -> kandidat (user_id, product_id, score)
  - score_pairs(df)    -> skor dot product untuk pasangan (user_id, product_id) mana pun
Model di-cache ke cache/sas_{cut}.pt
"""
import gc
import math
import time
import numpy as np
import polars as pl
import torch
import torch.nn as nn
import v2_pipeline as P

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CFG = dict(maxlen=64, d=128, layers=2, heads=2, drop=0.2, epochs=5, bs=512, nneg=4096, lr=1.5e-3, buy_w=3.0, min_cnt=2)
import os as _os
SAS_TAG = _os.environ.get("SAS_TAG", "")     # v9: model seed lain -> cache/sas_{cut}{TAG}.pt
for _k, _e in (("d", "SAS_D"), ("maxlen", "SAS_LEN"), ("epochs", "SAS_EP"), ("layers", "SAS_LAYERS")):
    if _os.environ.get(_e):
        CFG[_k] = int(_os.environ[_e])
CFG["bs"] = int(_os.environ.get("SAS_BS", CFG["bs"])); CFG["nneg"] = int(_os.environ.get("SAS_NNEG", CFG["nneg"]))


class SASRec(nn.Module):
    def __init__(self, n_items, c):
        super().__init__()
        d = c["d"]
        self.item = nn.Embedding(n_items + 1, d, padding_idx=0)
        self.typ = nn.Embedding(4, d, padding_idx=0)
        self.gap = nn.Embedding(32, d)       # selisih hari ke cut (dibucket), memberi info recency
        self.pos = nn.Embedding(c["maxlen"], d)
        layer = nn.TransformerEncoderLayer(d, c["heads"], d * 2, c["drop"], batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, c["layers"])
        self.ln = nn.LayerNorm(d)
        self.drop = nn.Dropout(c["drop"])
        self.maxlen = c["maxlen"]
        nn.init.normal_(self.item.weight, std=0.02)

    def forward(self, items, typ, gap):
        L = items.shape[1]
        pos = torch.arange(L - 1, -1, -1, device=items.device)[None]   # posisi dihitung dari belakang (item terbaru = 0)
        x = self.item(items) * math.sqrt(self.item.embedding_dim) + self.typ(typ) + self.gap(gap) + self.pos(pos)
        x = self.drop(x)
        mask = torch.triu(torch.ones(L, L, dtype=torch.bool, device=items.device), 1)
        h = self.enc(x, mask=mask, src_key_padding_mask=(items == 0))
        return self.ln(h)


def _gap_bucket(g):
    g = np.asarray(g)
    return np.minimum(np.where(g < 14, g, 14 + np.log2(np.maximum(g - 13, 1)).astype(int) * 2), 31)


def make_seqs(cut, c=CFG):
    ev, _ = P.load()
    h = ev.filter(pl.col("day") < cut)
    cnt = h.group_by("product_id").len().filter(pl.col("len") >= c["min_cnt"])
    vocab = cnt.select("product_id").sort("product_id").with_row_index("idx", offset=1).with_columns(pl.col("idx").cast(pl.Int32))
    h = (h.join(vocab, on="product_id")
           .with_columns((1 + pl.col("cart") + pl.col("buy") * 2).clip(1, 3).cast(pl.Int8).alias("t"),
                         (cut - pl.col("day")).alias("g"))
           .sort(["user_id", "day", "t"]))
    seq = (h.group_by("user_id", maintain_order=True)
             .agg(pl.col("idx").tail(c["maxlen"] + 1), pl.col("t").tail(c["maxlen"] + 1), pl.col("g").tail(c["maxlen"] + 1)))
    return vocab, seq


def _pad(col, L, dtype):
    """col: polars Series of lists -> array (n, L), rata kanan (item terbaru di kolom terakhir). Vektorisasi."""
    col = col.list.tail(L)
    lens = col.list.len().to_numpy().astype(np.int64)
    out = np.zeros((len(col), L), dtype=dtype)
    flat = col.explode().to_numpy()
    keep = np.repeat(lens > 0, np.maximum(lens, 1))
    flat = flat[keep]
    rows = np.repeat(np.arange(len(col)), lens)
    offs = np.arange(len(flat)) - np.repeat(np.cumsum(lens) - lens, lens)
    out[rows, L - lens[rows] + offs] = flat
    return out


@torch.enable_grad()
def train(cut, c=CFG, verbose=True):
    p = P.CACHE / f"sas_{cut}{SAS_TAG}.pt"
    vocab, seq = make_seqs(cut, c)
    if SAS_TAG:
        torch.manual_seed(P.SEED + 1000 + len(SAS_TAG))
    V = vocab.height
    model = SASRec(V, c).to(DEV)
    if p.exists():
        model.load_state_dict(torch.load(p, map_location=DEV))
        return model, vocab, seq
    t0 = time.time()
    seq_tr = seq.filter(pl.col("idx").list.len() >= 2)
    L = c["maxlen"] + 1
    I = _pad(seq_tr["idx"], L, np.int32)
    T = _pad(seq_tr["t"], L, np.int8)
    G = _pad(seq_tr["g"], L, np.int16)
    I = torch.from_numpy(I).to(DEV)                                  # int32 di GPU, .long() per batch
    T = torch.from_numpy(T).to(DEV)
    G = torch.from_numpy(_gap_bucket(G).astype(np.int8)).to(DEV)
    del seq_tr; gc.collect()
    n = I.shape[0]
    lens = (I > 0).sum(1).cpu()
    CH = c["bs"] * 64
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=0.01)
    steps = c["epochs"] * (n // c["bs"] + n // CH + 2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=c["lr"], total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda")
    g = torch.Generator().manual_seed(P.SEED + (1000 if SAS_TAG else 0))
    for ep in range(c["epochs"]):
        model.train()
        perm = torch.randperm(n, generator=g)
        batches = []
        for j in range(0, n, CH):     # bucketing: urutkan panjang di dalam potongan besar, lalu acak urutan batch
            ch = perm[j:j + CH]
            ch = ch[torch.argsort(lens[ch])]
            batches += [ch[i:i + c["bs"]] for i in range(0, len(ch), c["bs"])]
        order = torch.randperm(len(batches), generator=g).tolist()
        tot, cntb = 0.0, 0
        for bi in order:
            b = batches[bi]
            Lb = max(int(lens[b].max()), 2)
            b = b.to(DEV)
            it, ty, gp = I[b, -Lb:].long(), T[b, -Lb:].long(), G[b, -Lb:].long()
            inp, tin, gin = it[:, :-1], ty[:, :-1], gp[:, :-1]
            tgt, ttgt = it[:, 1:], ty[:, 1:]
            valid = (tgt > 0) & (inp > 0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hdd = model(inp, tin, gin)[valid]                          # (m, d)
                pos_e = model.item(tgt[valid])                              # (m, d)
                neg = torch.randint(1, V + 1, (c["nneg"],), device=DEV)
                neg_e = model.item(neg)                                     # (k, d)
                lp = (hdd * pos_e).sum(-1, keepdim=True)
                ln = hdd @ neg_e.T
                ln = ln.masked_fill(neg[None, :] == tgt[valid][:, None], -1e4)
                logits = torch.cat([lp, ln], 1).float()
                w = torch.where(ttgt[valid] == 3, c["buy_w"], 1.0)
                loss = (nn.functional.cross_entropy(logits, torch.zeros(len(logits), dtype=torch.long, device=DEV), reduction="none") * w).sum() / w.sum()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            if sched.last_epoch < steps - 1:
                sched.step()
            tot += loss.detach(); cntb += 1
        if verbose:
            print(f"    sas cut {cut} ep{ep} loss {float(tot)/cntb:.4f} n={n:,} ({time.time()-t0:.0f}s)", flush=True)
    torch.save(model.state_dict(), p)
    return model, vocab, seq


@torch.no_grad()
def user_vecs(model, seq, users, c=CFG):
    model.eval()
    s = pl.DataFrame({"user_id": users.cast(pl.Int32)}).join(seq, on="user_id", how="inner")
    L = c["maxlen"]
    I = torch.from_numpy(_pad(s["idx"], L, np.int32)).long()
    T = torch.from_numpy(_pad(s["t"], L, np.int8).astype(np.int64))
    G = torch.from_numpy(_gap_bucket(_pad(s["g"], L, np.int16)).astype(np.int64))
    out = []
    for i in range(0, len(I), 2048):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model(I[i:i + 2048].to(DEV), T[i:i + 2048].to(DEV), G[i:i + 2048].to(DEV))[:, -1]
        out.append(h.float())
    return s["user_id"], torch.cat(out)


class SasSource:
    """Cache per cut: model + user vectors. Dipakai oleh v3_build lewat extra_fn & pair_fn."""
    def __init__(self, k=150):
        self.k = k
        self.cache = {}

    def _get(self, cut, users):
        if cut not in self.cache:
            model, vocab, seq = train(cut)
            self.cache = {cut: (model, vocab, seq, {})}
        model, vocab, seq, uv = self.cache[cut]
        key = hash(tuple(np.sort(users.unique().to_numpy())))   # B4: kunci = isi himpunan, bukan ukuran
        if key not in uv:
            uv[key] = user_vecs(model, seq, users)
        return model, vocab, uv[key]

    def release(self):
        """Bebaskan VRAM (model + vektor) sebelum melatih XGB di GPU."""
        self.cache = {}
        import gc as _gc; _gc.collect()
        torch.cuda.empty_cache()

    @torch.no_grad()
    def topk(self, cut, users):
        model, vocab, (uids, U) = self._get(cut, users)
        E = model.item.weight.float()
        res_u, res_i, res_s = [], [], []
        for i in range(0, len(U), 1024):
            sc = U[i:i + 1024] @ E.T
            sc[:, 0] = -1e9
            v, ix = torch.topk(sc, self.k, dim=1)
            res_u.append(np.repeat(uids[i:i + 1024].to_numpy(), self.k))
            res_i.append(ix.flatten().cpu().numpy()); res_s.append(v.flatten().cpu().numpy())
        df = pl.DataFrame({"user_id": np.concatenate(res_u).astype(np.int32), "idx": np.concatenate(res_i).astype(np.int32),
                           "score": np.concatenate(res_s).astype(np.float32)})
        return {"sas": df.join(vocab, on="idx").select("user_id", "product_id", "score")}

    @torch.no_grad()
    def score_pairs(self, cut, df):
        users = df["user_id"].unique()
        model, vocab, (uids, U) = self._get(cut, users)
        E = model.item.weight.float()
        urow = pl.DataFrame({"user_id": uids, "urow": np.arange(len(uids), dtype=np.int32)})
        x = df.select("user_id", "product_id").with_row_index("r").join(urow, on="user_id", how="left").join(vocab, on="product_id", how="left")
        ok = x["urow"].is_not_null() & x["idx"].is_not_null()
        xs = x.filter(ok)
        out = np.full(df.height, np.nan, dtype=np.float32)
        ur = torch.from_numpy(xs["urow"].to_numpy()).long()
        ir = torch.from_numpy(xs["idx"].to_numpy()).long()
        vals = []
        for i in range(0, len(ur), 1_000_000):
            a = U[ur[i:i + 1_000_000].to(DEV)]
            b = E[ir[i:i + 1_000_000].to(DEV)]
            vals.append((a * b).sum(1).cpu().numpy())
        if vals:
            out[xs["r"].to_numpy()] = np.concatenate(vals)
        # P3: normalisasi skala -> log-softmax atas semua item & selisih ke skor maks user
        mx_l, lse_l = [], []
        for i in range(0, len(U), 1024):
            sc = U[i:i + 1024] @ E[1:].T
            mx_l.append(sc.max(1).values); lse_l.append(torch.logsumexp(sc, 1))
        um = pl.DataFrame({"user_id": uids, "m": torch.cat(mx_l).cpu().numpy(), "l": torch.cat(lse_l).cpu().numpy()})
        j = df.select("user_id").join(um, on="user_id", how="left", maintain_order="left")
        logp = (out - j["l"].to_numpy()).astype(np.float32)
        gap = (j["m"].to_numpy() - out).astype(np.float32)
        return logp, gap
