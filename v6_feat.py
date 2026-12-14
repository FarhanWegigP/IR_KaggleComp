"""Fitur NWB-2 untuk ranker (opsi hybrid): skor model v6 (dilatih dengan data < cut) untuk pasangan (user, produk).

Model per cut ada di cache/v6_{exp}_{cut}.pt (dilatih oleh v6_nwb2.py --cut {cut}). Model untuk cut c hanya melihat
data hari < c, dan fitur dihitung pada anchor t = c, jadi aman dipakai untuk frame train (cut 57..78) maupun eval/test.

Fitur:
  nwb_s     skor mentah (logit)
  nwb_lp    log-softmax atas semua produk
  nwb_rk    peringkat produk di antara semua produk untuk user itu (1 = teratas)
  nwb_gap   selisih skor dengan skor teratas user
"""
import json
import time

import numpy as np
import polars as pl
import torch

import v2_pipeline as P
import v6_nwb2 as N

EXP = "h11"
BS = int(__import__("os").environ.get("NWB_BS", 1024))
CFG_G11 = dict(N.CFG)
CFG_G11.update(json.loads('{"item_feats":true,"ctx":true,"arch":"hstu","fourier":true,"repeat_head":true,"bs":1024,'
                          '"lr":0.001,"drop":0.2,"wd":0.05,"tok_drop":0.2,"aux_cap":60,"aux_click":1.0,"aux_next":1.0,'
                          '"xhead":true,"epochs":2}'))


@torch.no_grad()
def pair_feats(cut, keys, exp=EXP, cfg=CFG_G11, model_cut=None):
    """model_cut < cut: model basi (dilatih sampai model_cut) diterapkan ke riwayat < cut."""
    t0 = time.time()
    mc = model_cut or cut
    cfg = dict(cfg, vocab_cut=mc)
    D = N.Data(cut, cfg)
    model = N.Model(D, cfg).to(N.DEV)
    model.load_state_dict(torch.load(P.CACHE / f"v6_{exp}_{mc}.pt", map_location=N.DEV))
    model.eval()
    k = keys.select("user_id", "product_id").with_row_index("r")
    uid, st, en = D.eval_samples(k["user_id"].unique())
    urow = pl.DataFrame({"user_id": uid, "ur_": np.arange(len(uid), dtype=np.int64)})
    x = k.join(urow, on="user_id", how="left").join(D.vocab, on="product_id", how="left").sort("ur_", nulls_last=True)
    out_s = np.full(k.height, np.nan, np.float32); out_lp = out_s.copy(); out_rk = out_s.copy(); out_gap = out_s.copy()
    xs = x.filter(pl.col("ur_").is_not_null() & pl.col("idx").is_not_null())
    ur_all = xs["ur_"].to_numpy(); idx_all = xs["idx"].to_numpy().astype(np.int64); r_all = xs["r"].to_numpy()
    bounds = np.searchsorted(ur_all, np.arange(0, len(uid) + BS, BS))
    for bi, i in enumerate(range(0, len(uid), BS)):
        a, b = bounds[bi], bounds[bi + 1]
        if a == b:
            continue
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s, _ = model.scores(D, torch.from_numpy(st[i:i + BS]).to(N.DEV), torch.from_numpy(en[i:i + BS]).to(N.DEV), cut)
        s = s.float()
        lse = torch.logsumexp(s, 1)
        mx = s.max(1).values
        rr = torch.from_numpy(ur_all[a:b] - i).to(N.DEV)
        ii = torch.from_numpy(idx_all[a:b]).to(N.DEV)
        v = s[rr, ii]
        # peringkat = jumlah produk dengan skor > v, + 1  (searchsorted per baris user, hemat memori)
        asc = s.sort(1).values
        first = torch.searchsorted(rr, torch.arange(s.shape[0], device=N.DEV))      # awal tiap user (rr terurut)
        pos = torch.arange(len(rr), device=N.DEV) - first[rr]
        M = int(pos.max()) + 1
        vm = torch.full((s.shape[0], M), float("inf"), device=N.DEV)
        vm[rr, pos] = v
        cnt_le = torch.searchsorted(asc, vm, right=True)
        rank = (s.shape[1] - cnt_le)[rr, pos].float() + 1
        rows = r_all[a:b]
        out_s[rows] = v.cpu().numpy(); out_lp[rows] = (v - lse[rr]).cpu().numpy()
        out_rk[rows] = rank.cpu().numpy(); out_gap[rows] = (mx[rr] - v).cpu().numpy()
    del model, D
    torch.cuda.empty_cache()
    res = keys.select("user_id", "product_id").with_columns(
        pl.Series("nwb_s", out_s), pl.Series("nwb_lp", out_lp), pl.Series("nwb_rk", out_rk), pl.Series("nwb_gap", out_gap))
    print(f"    nwb fitur cut {cut}: {k.height:,} pasangan, terisi {np.isfinite(out_s).mean():.1%} ({time.time()-t0:.0f}s)", flush=True)
    return res
