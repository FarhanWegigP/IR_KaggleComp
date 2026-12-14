"""NWB-2: model neural end-to-end dari nol (lihat PLAN_NWB2.md).

Input hanya event + item.csv. Tidak memakai bobot/kandidat/fitur/skor pipeline lama.
Sampel = (user, anchor t): riwayat hari < t -> produk yang DIBELI di [t, t+7). Anchor harian.
Loss: full softmax multi-label atas semua produk (vocab = produk yang muncul sebelum cut).

python v6_nwb2.py --cut 78 --exp f0 [--cfg '{"d":256,"layers":4}']
python v6_nwb2.py --cut 85 --exp f0 --epochs N        (test: tulis output/subs/v6_{exp}.csv + cache/v6p_{exp}_85.parquet)
"""
import argparse
import gc
import json
import math
import time

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

import v2_pipeline as P   # hanya pemuat data mentah + definisi target/metrik

DEV = "cuda"
RES = P.OUT_DIR / "v6_results.tsv"
CFG = dict(maxlen=100, d=256, layers=4, heads=4, drop=0.1, epochs=12, bs=512, lr=1e-3, wd=0.01, warm=0.05,
           amin=14, seed=42,
           item_feats=False,      # F1: item tower (kategori/brand/harga + popularitas dinamis sebelum t)
           ctx=False,             # F1: konteks anchor (hari dalam minggu, regime >= d76)
           arch="tf",             # tf | hstu (F2)
           fourier=False,         # F2: time encoding Fourier
           repeat_head=False,     # F2: kepala repeat + gate
           xhead=False, xk=150,
           rep_len=0,             # >0: kepala repeat/xhead membaca riwayat sepanjang ini (transformer tetap maxlen)   # kepala target-attention: rerank top-xk per user terhadap riwayat
           aux_next=0.0, cl=0.0,  # F3: loss bantu
           aux_click=0.0,         # F3: bobot loss bantu "produk yang diklik/di-cart (tanpa beli) di [t, t+7)"
           aux_cap=30,
           next_max=8192, next_neg=4096,  # aux_next: posisi maks per batch, negatif acak
           nb_n=0,                # jumlah sampel (user, t) non-pembeli
           nb_click=True,         # False: sampel non-pembeli tidak ikut loss klik (hanya next-event)
           anomaly_w=0.3,         # bobot sampel yang target-window-nya kena d45-47
           tok_drop=0.0,          # buang acak event riwayat saat training (anti-hafalan)
           mask_future=True,      # sembunyikan produk yang pertama muncul >= t saat training
           rec_tau=0.0,           # F3: bobot anchor exp(-(cut-7-t)/tau); 0 = mati
           eval_every=1)
GAP_B = 32
WINS = (1, 3, 7, 14, 28)


# ============================================================ data
class Data:
    def __init__(self, cut, c):
        t0 = time.time()
        ev, it = P.load()
        e = ev.filter(pl.col("day") < cut)
        self.cut = cut
        # vocab_cut: pakai vocab model yang dilatih di cut lebih awal (v9_xstale.py); bawaan = cut sendiri
        vocab = (e.filter(pl.col("day") < c.get("vocab_cut", cut)).select("product_id").unique().sort("product_id")
                  .with_row_index("idx", offset=1))
        self.vocab = vocab.with_columns(pl.col("idx").cast(pl.Int32))
        self.V = vocab.height
        e = (e.join(self.vocab, on="product_id")
               .with_columns((1 + pl.col("cart") + 2 * pl.col("buy")).cast(pl.Int8).alias("ty")))
        users = e.select("user_id").unique().sort("user_id").with_row_index("ur")
        self.users = users.with_columns(pl.col("ur").cast(pl.Int64))
        tok = e.join(self.users, on="user_id").sort(["ur", "day", "ty", "idx"])
        self.K = (tok["ur"].to_numpy().astype(np.int64) * 1024 + tok["day"].to_numpy().astype(np.int64))
        self.titem = torch.from_numpy(tok["idx"].to_numpy().astype(np.int64)).to(DEV)
        self.ttype = torch.from_numpy(tok["ty"].to_numpy().astype(np.int64)).to(DEV)
        self.tday = torch.from_numpy(tok["day"].to_numpy().astype(np.int64)).to(DEV)
        self.seen = tok.select("user_id", "product_id").unique()

        # ---- sampel latih: setiap beli (u, i, d) -> anchor t di [d-6, d] ∩ [amin, cut-7]
        b = e.filter((pl.col("buy") == 1) & (pl.col("day") >= c["amin"])).select("user_id", "idx", "day").unique()
        rows = []
        for k in range(7):
            rows.append(b.with_columns((pl.col("day") - k).alias("t")))
        pairs = (pl.concat(rows).filter((pl.col("t") >= c["amin"]) & (pl.col("t") <= cut - 7))
                   .select("user_id", "t", "idx").unique()
                   .join(self.users, on="user_id"))
        samp = pairs.select("user_id", "ur", "t").unique().with_columns(pl.lit(True).alias("buyer"))
        # ---- sampel tambahan dari user TIDAK membeli (hanya target bantu klik)
        if c["nb_n"] > 0:
            nbx = e.filter((pl.col("buy") == 0) & (pl.col("day") >= c["amin"])).select("user_id", "day").unique()
            nb = (pl.concat([nbx.with_columns((pl.col("day") - k).alias("t")) for k in range(7)])
                    .filter((pl.col("t") >= c["amin"]) & (pl.col("t") <= cut - 7)).select("user_id", "t").unique()
                    .join(samp.select("user_id", "t"), on=["user_id", "t"], how="anti"))
            nb = nb.sample(n=min(c["nb_n"], nb.height), seed=c["seed"]).join(self.users, on="user_id")
            samp = pl.concat([samp, nb.select("user_id", "ur", "t").with_columns(pl.lit(False).alias("buyer"))])
            del nbx, nb
        s_ur = samp["ur"].to_numpy(); s_t = samp["t"].to_numpy().astype(np.int64)
        st = np.searchsorted(self.K, s_ur * 1024, "left")
        en = np.searchsorted(self.K, s_ur * 1024 + s_t, "left")
        samp = samp.with_columns(pl.Series("st", st), pl.Series("en", en)).filter(pl.col("en") > pl.col("st"))
        samp = samp.sort(["t", "ur"]).with_row_index("sid")
        tg = pairs.join(samp.select("sid", "user_id", "t"), on=["user_id", "t"]).sort("sid")
        cnt = np.bincount(tg["sid"].to_numpy(), minlength=samp.height)
        self.toff = np.r_[0, np.cumsum(cnt)].astype(np.int64)
        self.tflat = tg["idx"].to_numpy().astype(np.int64)
        self.s_st = samp["st"].to_numpy().astype(np.int64)
        self.s_en = samp["en"].to_numpy().astype(np.int64)
        self.s_t = samp["t"].to_numpy().astype(np.int64)
        # bobot: window target menyentuh anomali d45-47
        self.s_w = np.where((self.s_t <= 47) & (self.s_t + 6 >= 45), c["anomaly_w"], 1.0).astype(np.float32)
        if c["rec_tau"] > 0:
            self.s_w = (self.s_w * np.exp(-(cut - 7 - self.s_t) / c["rec_tau"])).astype(np.float32)
        n_buyer = int(samp["buyer"].sum())

        # ---- target bantu: interaksi non-beli di [t, t+7) (maks aux_cap per sampel, terdekat ke t dulu)
        if c["aux_click"] > 0:
            cx = e.filter((pl.col("buy") == 0) & (pl.col("day") >= c["amin"])).select("user_id", "idx", "day")
            key = (samp if c["nb_click"] else samp.filter(pl.col("buyer"))).select("sid", "user_id", "t")
            parts = []
            for k in range(7):
                parts.append(cx.with_columns((pl.col("day") - k).alias("t")).join(key, on=["user_id", "t"]).select("sid", "idx", "day"))
            cl = (pl.concat(parts).group_by(["sid", "idx"]).agg(pl.col("day").min())
                    .sort(["sid", "day"]).group_by("sid", maintain_order=True).head(c["aux_cap"]).sort("sid"))
            del parts, cx
            cc = np.bincount(cl["sid"].to_numpy(), minlength=samp.height)
            self.coff = np.r_[0, np.cumsum(cc)].astype(np.int64)
            self.cflat = cl["idx"].to_numpy().astype(np.int64)
            print(f"  sampel: {n_buyer:,} pembeli + {samp.height-n_buyer:,} non-pembeli | target bantu klik: {len(self.cflat):,} pasangan", flush=True)

        # ---- fitur item (F1)
        # ID kategori/brand deterministik (urut teks). Categorical polars di P.load berbeda antar-proses.
        itd = it.select("product_id", "price",
                        pl.col("cat").rank("dense").cast(pl.Int64).alias("cat_id"),
                        pl.col("category1").fill_null("").rank("dense").cast(pl.Int64).alias("cat1_id"),
                        pl.col("brand").rank("dense").cast(pl.Int64).alias("brand_id"))
        itf = self.vocab.join(itd, on="product_id", how="left").sort("idx")
        def col(x):
            return np.r_[0, (itf[x].fill_null(-1).to_numpy() + 1)].astype(np.int64)
        self.icat, self.icat1, self.ibr = col("cat_id"), col("cat1_id"), col("brand_id")
        pr = itf["price"].fill_null(np.nan).to_numpy()
        qs = np.nanquantile(pr, np.linspace(0, 1, 33)[1:-1])
        self.iprice = np.r_[0, np.where(np.isnan(pr), 0, np.searchsorted(qs, np.nan_to_num(pr)) + 1)].astype(np.int64)
        # hitungan harian per item [cut+1, V+1, 3] kumulatif
        dc = e.group_by(["day", "idx"]).agg(pl.col("click").sum(), pl.col("cart").sum(), pl.col("buy").sum())
        C = torch.zeros(cut + 1, self.V + 1, 3)
        d_ = torch.from_numpy(dc["day"].to_numpy().astype(np.int64)) + 1
        i_ = torch.from_numpy(dc["idx"].to_numpy().astype(np.int64))
        C[d_, i_] = torch.from_numpy(dc.select("click", "cart", "buy").to_numpy().astype(np.float32))
        self.cum = C.cumsum(0).to(DEV)                       # cum[t] = jumlah hari < t
        fs = e.group_by("idx").agg(pl.col("day").min())
        first = np.full(self.V + 1, 10_000, dtype=np.int64)
        first[fs["idx"].to_numpy()] = fs["day"].to_numpy()
        self.first = torch.from_numpy(first).to(DEV)
        self.first_np = first
        self.istat = {k: torch.from_numpy(getattr(self, k)).to(DEV) for k in ("icat", "icat1", "ibr", "iprice")}
        print(f"[data cut {cut}] {tok.height:,} token, {self.users.height:,} user, V {self.V:,}, "
              f"{samp.height:,} sampel latih, {len(self.tflat):,} pasangan beli ({time.time()-t0:.0f}s)", flush=True)

    def dyn_feats(self, t):
        """fitur popularitas item sebelum hari t -> [V+1, 3*len(WINS)+2]"""
        cur = self.cum[t]
        fs = [torch.log1p(cur - self.cum[max(t - w, 0)]) for w in WINS]
        age = (t - self.first).clamp(min=-1, max=90).float()
        seen = (age >= 0).float()
        fs += [(age.clamp(min=0) / 90.0)[:, None], seen[:, None]]
        return torch.cat(fs, 1)

    def eval_samples(self, users):
        u = pl.DataFrame({"user_id": users.cast(pl.Int32).unique()}).join(self.users, on="user_id", how="inner")
        ur = u["ur"].to_numpy()
        st = np.searchsorted(self.K, ur * 1024, "left")
        en = np.searchsorted(self.K, ur * 1024 + self.cut, "left")
        return u["user_id"], st.astype(np.int64), en.astype(np.int64)


# ============================================================ model
def gap_bucket(g):
    return (torch.log2(g.float() + 1) * 4).long().clamp(0, GAP_B - 1)


class Fourier(nn.Module):
    def __init__(self, d, n=16):
        super().__init__()
        self.register_buffer("w", 2 * math.pi / torch.logspace(0, math.log10(120), n))
        self.lin = nn.Linear(2 * n + 1, d)

    def forward(self, g):
        x = g.float()[..., None] * self.w
        return self.lin(torch.cat([x.sin(), x.cos(), torch.log1p(g.float())[..., None] / 5], -1))


class HSTULayer(nn.Module):
    """Zhai dkk. 2024: pointwise aggregated attention (SiLU), gating U, relative time bias."""
    def __init__(self, d, h, drop):
        super().__init__()
        self.h, self.dh = h, d // h
        self.ln = nn.LayerNorm(d)
        self.uvqk = nn.Linear(d, 4 * d)
        self.o = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.tb = nn.Embedding(GAP_B, h)
        self.drop = nn.Dropout(drop)

    def forward(self, x, valid, gb_rel, causal=False):
        B, L, d = x.shape
        u, v, q, k = F.silu(self.uvqk(self.ln(x))).chunk(4, -1)
        q = q.view(B, L, self.h, self.dh).transpose(1, 2)
        k = k.view(B, L, self.h, self.dh).transpose(1, 2)
        v = v.view(B, L, self.h, self.dh).transpose(1, 2)
        a = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh) + self.tb(gb_rel).permute(0, 3, 1, 2)
        m = valid[:, None, None, :].to(a.dtype)
        if causal:
            m = m * torch.ones(L, L, device=x.device, dtype=a.dtype).tril()[None, None]
        a = F.silu(a) * m / m.sum(-1, keepdim=True).clamp(min=1)
        y = (a @ v).transpose(1, 2).reshape(B, L, d)
        return x + self.drop(self.o(self.ln2(y) * u))


class Model(nn.Module):
    def __init__(self, D, c):
        super().__init__()
        d = c["d"]
        self.c = c
        V = D.V
        self.emb = nn.Embedding(V + 1, d, padding_idx=0)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.bias = nn.Parameter(torch.zeros(V + 1))
        self.cbias = nn.Parameter(torch.zeros(V + 1))      # bias khusus tugas bantu klik
        self.typ = nn.Embedding(5, d, padding_idx=0)
        self.gap = Fourier(d) if c["fourier"] else nn.Embedding(GAP_B, d)
        self.pos = nn.Embedding(c["maxlen"] + 1, d)
        self.q = nn.Parameter(torch.randn(d) * 0.02)
        for m in (self.typ, self.pos) + (() if c["fourier"] else (self.gap,)):
            nn.init.normal_(m.weight, std=0.02)
        if c["item_feats"]:
            ncat, ncat1, nbr = int(D.icat.max()) + 1, int(D.icat1.max()) + 1, int(D.ibr.max()) + 1
            self.e_cat, self.e_cat1, self.e_br, self.e_pr = (nn.Embedding(ncat, d // 4), nn.Embedding(ncat1, d // 4),
                                                             nn.Embedding(nbr, d // 4), nn.Embedding(34, d // 4))
            nd = 3 * len(WINS) + 2
            self.itow = nn.Sequential(nn.Linear(d + nd, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
            self.ibias = nn.Sequential(nn.Linear(nd, 64), nn.SiLU(), nn.Linear(64, 1))
        if c["ctx"]:
            self.dow = nn.Embedding(7, d)
            self.reg = nn.Embedding(2, d)
        if c["arch"] == "tf":
            layer = nn.TransformerEncoderLayer(d, c["heads"], 4 * d, c["drop"], batch_first=True, norm_first=True, activation="gelu")
            self.enc = nn.TransformerEncoder(layer, c["layers"], enable_nested_tensor=False)
        else:
            self.enc = nn.ModuleList([HSTULayer(d, c["heads"], c["drop"]) for _ in range(c["layers"])])
        self.ln = nn.LayerNorm(d)
        self.drop = nn.Dropout(c["drop"])
        if c.get("xhead"):
            self.x_tb = nn.Embedding(GAP_B, 1)            # bias kebaruan untuk atensi kandidat -> riwayat
            nn.init.zeros_(self.x_tb.weight)
            self.x_typ = nn.Embedding(5, d, padding_idx=0)
            nn.init.normal_(self.x_typ.weight, std=0.02)
            self.x_mlp = nn.Sequential(nn.Linear(3 * d + 4, 256), nn.SiLU(), nn.Dropout(c["drop"]), nn.Linear(256, 1))
            nn.init.zeros_(self.x_mlp[-1].weight); nn.init.zeros_(self.x_mlp[-1].bias)
        if c["repeat_head"]:
            # fitur repeat per (user, item di riwayat): jumlah per tipe, recency, + interaksi dgn u
            rh = c.get("rep_hid", 256)
            nin = 10 if c.get("rep_mode", "full") == "lite" else 2 * d + 9
            self.rep = nn.Sequential(nn.Dropout(c.get("rep_drop", 0.0)), nn.Linear(nin, rh), nn.SiLU(),
                                     nn.Dropout(c.get("rep_drop", 0.0)), nn.Linear(rh, 1))

    # ---- tabel item untuk anchor t: [V+1, d], bias [V+1]
    def items(self, D, t):
        E = self.emb.weight
        b = self.bias
        if self.c["item_feats"]:
            s = D.istat
            dyn = D.dyn_feats(t)
            st = torch.cat([self.e_cat(s["icat"]), self.e_cat1(s["icat1"]), self.e_br(s["ibr"]), self.e_pr(s["iprice"])], 1)
            E = E + self.itow(torch.cat([st, dyn], 1))
            b = b + self.ibias(dyn)[:, 0]
        return E, b

    def user(self, D, E, st, en, t):
        """st, en: [B] posisi token; t: int anchor. -> u [B, d], (it, ty, gap, valid) untuk kepala repeat"""
        L = int(min(self.c["maxlen"], int((en - st).max())))
        pos = en[:, None] - L + torch.arange(L, device=DEV)[None]
        valid = pos >= st[:, None]
        if self.training and self.c["tok_drop"] > 0:
            keep = torch.rand(valid.shape, device=DEV) >= self.c["tok_drop"]
            keep[:, -1] = True                      # event terbaru selalu dipertahankan
            valid = valid & keep
        pos = pos.clamp(min=0)
        it = D.titem[pos] * valid
        ty = D.ttype[pos] * valid
        g = (t - D.tday[pos]).clamp(min=0) * valid
        x = E[it] + self.typ(ty)
        x = x + (self.gap(g) if self.c["fourier"] else self.gap(gap_bucket(g)))
        x = x + self.pos(torch.arange(L, 0, -1, device=DEV))[None]
        q = self.q.expand(len(st), -1)
        if self.c["ctx"]:
            q = q + self.dow(torch.full((len(st),), t % 7, device=DEV))
        x = torch.cat([x, q[:, None]], 1)
        vq = torch.cat([valid, torch.ones(len(st), 1, dtype=torch.bool, device=DEV)], 1)
        x = self.drop(x)
        if self.c["arch"] == "tf":
            h = self.enc(x, src_key_padding_mask=~vq)
        else:
            gq = torch.cat([g, torch.zeros(len(st), 1, dtype=g.dtype, device=DEV)], 1)
            rel = gap_bucket((gq[:, :, None] - gq[:, None, :]).abs())
            h = x
            for lay in self.enc:
                h = lay(h, vq, rel, causal=self.c["aux_next"] > 0)
        if self.training and self.c["aux_next"] > 0:
            self._tok = (self.ln(h[:, :-1]), it, valid)
        hist = (it, ty, g, valid)
        R = self.c.get("rep_len", 0)
        if R > L:
            L2 = int(min(R, int((en - st).max())))
            if L2 > L:
                pos2 = en[:, None] - L2 + torch.arange(L2, device=DEV)[None]
                v2 = pos2 >= st[:, None]
                if self.training and self.c["tok_drop"] > 0:
                    k2 = torch.rand(v2.shape, device=DEV) >= self.c["tok_drop"]
                    k2[:, -1] = True
                    v2 = v2 & k2
                pos2 = pos2.clamp(min=0)
                hist = (D.titem[pos2] * v2, D.ttype[pos2] * v2, (t - D.tday[pos2]).clamp(min=0) * v2, v2)
        return self.ln(h[:, -1]), hist

    def scores(self, D, st, en, t):
        E, b = self.items(D, t)
        self._E = E
        u, hist = self.user(D, E, st, en, t)
        s = u @ E.T + b
        s[:, 0] = -1e4
        if self.c["repeat_head"]:
            s = s + self.repeat_bonus(u, E, hist, s.shape[1])
        if self.c.get("xhead"):
            s = self.cross_bonus(s, u, E, hist)
        return s, u

    def cross_bonus(self, s, u, E, hist):
        """Target-attention: tiap kandidat top-xk 'membaca' riwayat user (gaya DIN), hasilnya skor tambahan."""
        it, ty, g, valid = hist
        with torch.no_grad():
            cand = torch.topk(s.float(), self.c["xk"], 1).indices                     # [B, K]
        Ec = E[cand]                                                                   # [B, K, d]
        Eh = E[it]                                                                     # [B, L, d]
        d = Ec.shape[-1]
        sim = (Ec @ Eh.transpose(1, 2)) / math.sqrt(d)                                 # [B, K, L]
        att = sim + self.x_tb(gap_bucket(g))[:, None, :, 0]
        att = att.masked_fill(~valid[:, None, :], -1e4)
        w = torch.softmax(att.float(), -1).to(Ec.dtype)
        pooled = w @ (Eh + self.x_typ(ty))                                             # [B, K, d]
        simm = sim.masked_fill(~valid[:, None, :], -1e4)
        last = sim[:, :, -1:] * valid[:, None, -1:]                                    # kemiripan dgn event terbaru
        feats = torch.cat([simm.max(-1, keepdim=True).values.float(), last.float(),
                           (torch.sigmoid(sim.float()) * valid[:, None, :]).sum(-1, keepdim=True) / valid.sum(1).clamp(min=1)[:, None, None],
                           torch.log1p(valid.sum(1).float())[:, None, None].expand(-1, Ec.shape[1], 1)], -1)
        z = self.x_mlp(torch.cat([Ec * u[:, None, :].to(Ec.dtype), pooled * Ec, pooled, feats.to(Ec.dtype)], -1))[..., 0]
        return s.scatter_add(1, cand, z.to(s.dtype))

    def repeat_bonus(self, u, E, hist, V1):
        it, ty, g, valid = hist
        B, L = it.shape
        # agregasi per (baris, item) lewat scatter ke matriks [B, V+1] untuk fitur jumlah/recency
        # versi hemat memori: fitur per token, lalu agregasi per item unik via index_reduce
        key = it + torch.arange(B, device=DEV)[:, None] * V1
        kv = key[valid]
        uniq, inv = torch.unique(kv, return_inverse=True)
        n = len(uniq)
        tyv, gv = ty[valid], g[valid].float()
        feats = torch.zeros(n, 9, device=DEV)
        for k in range(1, 5):
            feats[:, k - 1].index_add_(0, inv, (tyv == k).float())
        feats[:, 4] = torch.full((n,), 1e4, device=DEV).scatter_reduce(0, inv, gv, "amin")
        feats[:, 5] = torch.zeros(n, device=DEV).scatter_reduce(0, inv, gv, "amax")
        feats[:, :4] = torch.log1p(feats[:, :4])
        feats[:, 6] = torch.log1p(feats[:, 4]); feats[:, 7] = torch.log1p(feats[:, 5])
        feats[:, 4] = (feats[:, 4] <= 2).float(); feats[:, 5] = (feats[:, 5] <= 7).float()
        # posisi kemunculan terakhir dihitung dari belakang (0 = event paling baru)
        pv = (L - 1 - torch.arange(L, device=DEV))[None, :].expand(B, L)[valid].float()
        feats[:, 8] = torch.log1p(torch.full((n,), 1e4, device=DEV).scatter_reduce(0, inv, pv, "amin"))
        row, item = uniq // V1, uniq % V1
        if self.c.get("rep_mode", "full") == "lite":
            z = self.rep(torch.cat([feats, (u[row].float() * E[item].float()).sum(1, keepdim=True)], 1))[:, 0]
        else:
            z = self.rep(torch.cat([u[row], E[item], feats], 1).to(u.dtype))[:, 0]
        bonus = torch.zeros(B, V1, device=DEV, dtype=z.dtype)
        bonus[row, item] = z
        return bonus


# ============================================================ training / eval
def batches(D, c, rng):
    out = []
    for t in np.unique(D.s_t):
        ids = np.where(D.s_t == t)[0]
        rng.shuffle(ids)
        out += [(int(t), ids[i:i + c["bs"]]) for i in range(0, len(ids), c["bs"])]
    rng.shuffle(out)
    return out


def targets(D, ids, off_=None, flat=None):
    toff = D.toff if off_ is None else off_
    tflat = D.tflat if flat is None else flat
    cnt = toff[ids + 1] - toff[ids]
    rows = np.repeat(np.arange(len(ids)), cnt)
    off = np.repeat(toff[ids] - np.r_[0, np.cumsum(cnt)[:-1]], cnt)
    items = tflat[np.arange(cnt.sum()) + off]
    return rows, items


@torch.no_grad()
def evaluate(model, D, users, truth=None, k=300):
    model.eval()
    uid, st, en = D.eval_samples(users)
    tops = []
    for i in range(0, len(st), 1024):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s, _ = model.scores(D, torch.from_numpy(st[i:i + 1024]).to(DEV), torch.from_numpy(en[i:i + 1024]).to(DEV), D.cut)
        v, ix = torch.topk(s.float(), k, 1)
        tops.append((ix.cpu().numpy(), v.cpu().numpy()))
    ix = np.concatenate([a for a, _ in tops]); sv = np.concatenate([b for _, b in tops])
    pid = np.r_[0, D.vocab["product_id"].to_numpy()][ix]
    top = pl.DataFrame({"user_id": np.repeat(uid.to_numpy(), k).astype(np.int32), "product_id": pid.ravel().astype(np.int32),
                        "s": sv.ravel().astype(np.float32), "r": np.tile(np.arange(1, k + 1), len(uid)).astype(np.int16)})
    model.train()
    if truth is None:
        return top, None
    tv = truth.join(D.seen.with_columns(pl.lit(1).alias("rep")), on=["user_id", "product_id"], how="left")
    h = tv.join(top, on=["user_id", "product_id"], how="inner")
    n = tv.height
    out = {}
    for kk in (30, 100, 300):
        hk = h.filter(pl.col("r") <= kk)
        out[kk] = (hk.height / n, hk["rep"].is_not_null().sum() / n, hk["rep"].is_null().sum() / n)
    return top, out


def train(cut, c, exp):
    torch.manual_seed(c["seed"]); rng = np.random.default_rng(c["seed"])
    D = Data(cut, c)
    model = Model(D, c).to(DEV)
    npar = sum(p.numel() for p in model.parameters())
    print(f"[{exp}] cut {cut} model {npar/1e6:.1f}M param | cfg {json.dumps({k: v for k, v in c.items()})}", flush=True)
    dec, nodec = [], []
    for n_, p in model.named_parameters():
        (nodec if p.ndim < 2 or "bias" in n_ else dec).append(p)
    opt = torch.optim.AdamW([{"params": dec, "weight_decay": c["wd"]}, {"params": nodec, "weight_decay": 0.0}], lr=c["lr"], betas=(0.9, 0.98))
    nb = len(batches(D, c, np.random.default_rng(0)))
    total = c["epochs"] * nb
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / max(1, c["warm"] * total)) *
                                              0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    truth = P.week_target(cut) if cut != P.TEST_CUT else None
    hist = []
    for ep in range(c["epochs"]):
        t0 = time.time(); tot = 0.0; n = 0
        for t, ids in batches(D, c, rng):
            st = torch.from_numpy(D.s_st[ids]).to(DEV); en = torch.from_numpy(D.s_en[ids]).to(DEV)
            rows, items = targets(D, ids)
            if c["mask_future"]:
                ok = D.first_np[items] < t
                rows, items = rows[ok], items[ok]
            if len(rows) == 0 and c["aux_click"] == 0:
                continue
            w = torch.from_numpy(D.s_w[ids][rows]).to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s, u = model.scores(D, st, en, t)
            s = s.float()
            if c["mask_future"]:
                s = s.masked_fill((D.first >= t)[None, :], -1e4)
            lp = torch.log_softmax(s, 1)
            r_, i_ = torch.from_numpy(rows).to(DEV), torch.from_numpy(items).to(DEV)
            loss = -(lp[r_, i_] * w).sum() / max(len(rows), 1)
            if c["aux_click"] > 0:
                cr, ci = targets(D, ids, D.coff, D.cflat)
                if c["mask_future"]:
                    ok = D.first_np[ci] < t
                    cr, ci = cr[ok], ci[ok]
                if len(cr):
                    la = torch.log_softmax(s + model.cbias[None, :], 1)
                    loss = loss + c["aux_click"] * -(la[torch.from_numpy(cr).to(DEV), torch.from_numpy(ci).to(DEV)]).mean()
            if c["aux_next"] > 0:
                htok, itk, vk = model._tok
                m = vk[:, :-1] & vk[:, 1:]
                hs, tg_ = htok[:, :-1][m], itk[:, 1:][m]
                if len(hs) > c["next_max"]:
                    sel = torch.randperm(len(hs), device=DEV)[:c["next_max"]]
                    hs, tg_ = hs[sel], tg_[sel]
                if len(hs):
                    cand = torch.cat([tg_, torch.randint(1, D.V + 1, (c["next_neg"],), device=DEV)])
                    lg = hs.float() @ model._E[cand].float().T
                    dup = cand[None, :] == tg_[:, None]
                    dup[torch.arange(len(tg_), device=DEV), torch.arange(len(tg_), device=DEV)] = False
                    lg = lg.masked_fill(dup, -1e4)
                    loss = loss + c["aux_next"] * F.cross_entropy(lg, torch.arange(len(tg_), device=DEV))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += loss.item(); n += 1
        msg = f"  [{exp}] ep {ep+1}/{c['epochs']} loss {tot/n:.4f} ({time.time()-t0:.0f}s)"
        if truth is not None and ((ep + 1) % c["eval_every"] == 0 or ep + 1 == c["epochs"]):
            _, r = evaluate(model, D, truth["user_id"].unique(), truth)
            hist.append((ep + 1, r))
            msg += " | " + " ".join(f"@{k} {v[0]:.4f}(rep {v[1]:.4f} exp {v[2]:.4f})" for k, v in r.items())
        print(msg, flush=True)
    torch.save(model.state_dict(), P.CACHE / f"v6_{exp}_{cut}.pt")
    return model, D, truth, hist


def write_sub(top, name):
    users = P.sub_users()
    t30 = top.filter(pl.col("r") <= P.TOP_N).sort(["user_id", "r"])
    lists = dict(t30.group_by("user_id", maintain_order=True).agg(pl.col("product_id")).iter_rows())
    rows = [(u, ",".join(map(str, list(dict.fromkeys(lists[u]))[:P.TOP_N]))) for u in users.to_list()]
    out = pl.DataFrame(rows, schema=["user_id", "item_ids"], orient="row")
    lens = out["item_ids"].str.split(",").list
    assert out.height == users.len() and (lens.len() == P.TOP_N).all() and (lens.unique().list.len() == P.TOP_N).all()
    p = P.OUT_DIR / "subs" / f"{name}.csv"
    out.write_csv(p)
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cut", type=int, default=78)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    c = dict(CFG); c.update(json.loads(a.cfg))
    if a.epochs:
        c["epochs"] = a.epochs
    T0 = time.time()
    model, D, truth, hist = train(a.cut, c, a.exp)
    if a.cut == P.TEST_CUT:
        top, _ = evaluate(model, D, P.sub_users())
        top.write_parquet(P.CACHE / f"v6p_{a.exp}_85.parquet")
        print("submission:", write_sub(top, f"v6_{a.exp}"), flush=True)
    else:
        top, r = evaluate(model, D, truth["user_id"].unique(), truth)
        top.write_parquet(P.CACHE / f"v6p_{a.exp}_{a.cut}.parquet")
        best = max(hist, key=lambda x: x[1][30][0])
        new = not RES.exists()
        with open(RES, "a") as f:
            if new:
                f.write("time\texp\tcut\tr30\trep30\texp30\tr100\tr300\tbest_ep\tbest_r30\tmin\tnote\n")
            f.write(f"{time.strftime('%m-%d %H:%M')}\t{a.exp}\t{a.cut}\t{r[30][0]:.4f}\t{r[30][1]:.4f}\t{r[30][2]:.4f}\t"
                    f"{r[100][0]:.4f}\t{r[300][0]:.4f}\t{best[0]}\t{best[1][30][0]:.4f}\t{(time.time()-T0)/60:.1f}\t{a.note}\n")
        print(f"HASIL {a.exp} cut {a.cut}: @30 {r[30][0]:.4f} (rep {r[30][1]:.4f} exp {r[30][2]:.4f}) "
              f"@100 {r[100][0]:.4f} @300 {r[300][0]:.4f} | terbaik ep {best[0]} {best[1][30][0]:.4f} | {(time.time()-T0)/60:.1f} menit", flush=True)
