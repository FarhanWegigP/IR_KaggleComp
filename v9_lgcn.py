"""v9 LightGCN (He dkk. 2020, SIGIR, DOI 10.1145/3397271.3401063): CF graf user-item, propagasi 3 lapis tanpa bobot,
loss BPR. Sinyal multi-hop yang tidak ada di blend (covis/EASE = 1-hop item-item, SAS/NWB = sekuensial).
Per cut: graf dari interaksi 56 hari terakhir (day < cut, tanpa hari sale), bobot tepi = 1 (biner).
Item = top-N menurut jumlah user. Prediksi top-150 per user -> cache/v8p_lgcn_{cut}.parquet (kolom s).
python v9_lgcn.py 78            (probe recall + simpan prediksi)
"""
import sys, time, gc, os
import numpy as np, polars as pl, torch
import v2_pipeline as P, v3_build as B

CFG = dict(n_items=50000, d=64, layers=3, epochs=int(os.environ.get("LG_EP", 20)), bs=65536, lr=2e-3, reg=1e-4, window=56, k=150)
DEV = "cuda"


def graph(cut):
    h = B._ihist(cut).filter(pl.col("day") >= cut - CFG["window"])
    items = (h.select("user_id", "product_id").unique().group_by("product_id").len()
              .sort(["len", "product_id"], descending=[True, False]).head(CFG["n_items"])
              .select("product_id").with_row_index("j").with_columns(pl.col("j").cast(pl.Int64)))
    e = h.join(items, on="product_id").select("user_id", "j").unique()
    users = e.select("user_id").unique().sort("user_id").with_row_index("i").with_columns(pl.col("i").cast(pl.Int64))
    e = e.join(users, on="user_id")
    return users, items, e["i"].to_numpy(), e["j"].to_numpy()


def adj(nu, ni, ui, ij):
    n = nu + ni
    r = np.concatenate([ui, ij + nu]); c = np.concatenate([ij + nu, ui])
    deg = np.bincount(r, minlength=n).astype(np.float32)
    v = 1.0 / np.sqrt(deg[r] * deg[c])
    A = torch.sparse_coo_tensor(torch.from_numpy(np.stack([r, c])), torch.from_numpy(v.astype(np.float32)), (n, n)).coalesce()
    return A.to(DEV)


def propagate(A, E0, L):
    out, E = E0, E0
    for _ in range(L):
        E = torch.sparse.mm(A, E)
        out = out + E
    return out / (L + 1)


@torch.enable_grad()
def train(cut):
    t0 = time.time()
    users, items, ui, ij = graph(cut)
    nu, ni = users.height, items.height
    A = adj(nu, ni, ui, ij)
    E0 = torch.nn.Parameter(torch.randn(nu + ni, CFG["d"], device=DEV) * 0.1)
    opt = torch.optim.Adam([E0], lr=CFG["lr"])
    ui_t = torch.from_numpy(ui).to(DEV); ij_t = torch.from_numpy(ij).to(DEV)
    m = len(ui)
    for ep in range(CFG["epochs"]):
        perm = torch.randperm(m, device=DEV)
        tot = 0.0
        for s in range(0, m, CFG["bs"]):
            b = perm[s:s + CFG["bs"]]
            E = propagate(A, E0, CFG["layers"])
            u, p = ui_t[b], ij_t[b] + nu
            n = torch.randint(0, ni, (len(b),), device=DEV) + nu
            eu, ep_, en = E[u], E[p], E[n]
            loss = -torch.nn.functional.logsigmoid((eu * ep_).sum(1) - (eu * en).sum(1)).mean()
            loss = loss + CFG["reg"] * (E0[u].pow(2).sum() + E0[p].pow(2).sum() + E0[n].pow(2).sum()) / len(b)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.detach())
        print(f"  lgcn cut {cut} ep{ep} loss {tot / max(1, m // CFG['bs']):.4f} ({time.time() - t0:.0f}s)", flush=True)
    with torch.no_grad():
        E = propagate(A, E0, CFG["layers"])
    return users, items, E[:nu], E[nu:]


@torch.no_grad()
def predict(cut, users, items, EU, EI, target_users):
    tu = pl.DataFrame({"user_id": target_users.cast(users["user_id"].dtype)}).join(users, on="user_id")
    ru, rj, rs = [], [], []
    idx = torch.from_numpy(tu["i"].to_numpy()).to(DEV)
    for s in range(0, len(idx), 4096):
        sc = EU[idx[s:s + 4096]] @ EI.T
        v, ix = torch.topk(sc, CFG["k"], dim=1)
        ru.append(np.repeat(tu["user_id"].to_numpy()[s:s + 4096], CFG["k"])); rj.append(ix.flatten().cpu().numpy()); rs.append(v.flatten().cpu().numpy())
    df = pl.DataFrame({"user_id": np.concatenate(ru), "j": np.concatenate(rj).astype(np.int64), "s": np.concatenate(rs).astype(np.float32)})
    return df.join(items, on="j").select("user_id", "product_id", "s")


def load_or_train(cut):
    f = P.CACHE / f"lgcn_{cut}_{CFG['epochs']}.pt"
    if f.exists():
        d = torch.load(f, map_location=DEV)
        return pl.DataFrame(d["users"]), pl.DataFrame(d["items"]), d["EU"], d["EI"]
    users, items, EU, EI = train(cut)
    torch.save({"users": users.to_dict(as_series=False), "items": items.to_dict(as_series=False), "EU": EU, "EI": EI}, f)
    return users, items, EU, EI


@torch.no_grad()
def feats(cuts, pfx):
    for cut in cuts:
        out = P.CACHE / f"{pfx}g_{cut}.parquet"
        if out.exists():
            continue
        t0 = time.time()
        users, items, EU, EI = load_or_train(cut)
        keys = pl.read_parquet(P.CACHE / f"{pfx}_{cut}.parquet", columns=["user_id", "product_id"])
        x = (keys.with_row_index("r").join(users.with_columns(pl.col("user_id").cast(keys["user_id"].dtype)), on="user_id", how="left")
                 .join(items.with_columns(pl.col("product_id").cast(keys["product_id"].dtype)), on="product_id", how="left"))
        ok = (x["i"].is_not_null() & x["j"].is_not_null()).to_numpy()
        s = np.full(keys.height, np.nan, np.float32); rk = s.copy(); rel = s.copy()
        xi = x["i"].to_numpy()[ok].astype(np.int64); xj = x["j"].to_numpy()[ok].astype(np.int64)
        vals, ranks, rels = [], [], []
        for c0 in range(0, len(xi), 16384):
            ii = torch.from_numpy(xi[c0:c0 + 16384]).to(DEV); jj = torch.from_numpy(xj[c0:c0 + 16384]).to(DEV)
            S = EU[ii] @ EI.T
            v = S.gather(1, jj[:, None]).squeeze(1)
            vals.append(v.cpu().numpy()); ranks.append(((S > v[:, None]).sum(1) + 1).float().cpu().numpy())
            rels.append((v / S.max(1).values.clamp(min=1e-6)).cpu().numpy())
        if vals:
            s[ok] = np.concatenate(vals); rk[ok] = np.concatenate(ranks); rel[ok] = np.concatenate(rels)
        keys.with_columns(pl.Series("lg_s", s), pl.Series("lg_rel", rel), pl.Series("lg_rk", rk)).write_parquet(out)
        print(f"{pfx}g {cut}: {keys.height:,} baris, null {np.isnan(s).mean():.3f} [{time.time() - t0:.0f}s]", flush=True)
        del EU, EI; gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    if sys.argv[1] == "feats":
        feats([int(c) for c in sys.argv[2].split(",")], os.environ.get("V8PFX", "v8"))
        sys.exit()
    for cut in [int(c) for c in sys.argv[1].split(",")]:
        users, items, EU, EI = load_or_train(cut)
        tgt = pl.Series(P.sub_users()) if cut == P.TEST_CUT else P.week_target(cut)["user_id"].unique()
        pr = predict(cut, users, items, EU, EI, tgt)
        pr.write_parquet(P.CACHE / f"v8p_lgcn_{cut}.parquet")
        if cut != P.TEST_CUT:
            tv = P.week_target(cut)
            ev, _ = P.load()
            seen = ev.filter(pl.col("day") < cut).select("user_id", "product_id").unique().with_columns(pl.lit(1).alias("rep"))
            tv = tv.join(seen, on=["user_id", "product_id"], how="left")
            pr = pr.with_columns(pl.col("s").rank("ordinal", descending=True).over("user_id").alias("r"))
            for k in (30, 100):
                hh = tv.join(pr.filter(pl.col("r") <= k), on=["user_id", "product_id"], how="semi")
                print(f"LGCN cut {cut} @{k}: {hh.height / tv.height:.4f} explore {hh['rep'].is_null().sum() / tv.height:.4f}", flush=True)
        del EU, EI; gc.collect(); torch.cuda.empty_cache()
