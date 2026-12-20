"""v8 F1: model SEDERHANA dari nol, dioptimalkan langsung ke recall@30 (PLAN_V8.md).

Tahap:
  build(cut)  : kandidat + ±40 fitur transparan, dibangun dari nol (tanpa fitur/kandidat pipeline lama)
                -> cache/v8_{cut}.parquet
  model       : skor linear 2 kepala (repeat / explore) + geseran per user untuk kepala repeat.
                (1) dilatih listwise softmax di GPU (torch), lalu
                (2) disetel langsung ke recall@30 dengan Optuna CMA-ES (diinisialisasi dari (1)).
  validasi    : cut 71 (latih 57,60,64) dan 78 (latih 57..71). Test 85 (latih 57..78).

python v8_simple.py build 57,60,64,67,71,74,78,85
python v8_simple.py fit --val 71,78 [--trials 300]
python v8_simple.py fit --test
"""
import argparse
import gc
import json
import time

import numpy as np
import polars as pl
import torch

import v2_pipeline as P

SALE = (45, 47)
CUTS_ALL = [57, 60, 64, 67, 71, 74, 78]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
AGEB = [(0, 0), (1, 1), (2, 3), (4, 7), (8, 14), (15, 28), (29, 56)]
TOPN = 30


# ============================================================ BUILD
def _users(cut):
    if cut == P.TEST_CUT:
        return P.sub_users().to_frame("user_id")
    return P.week_target(cut).select("user_id").unique()


def build(cut):
    t0 = time.time()
    ev, it = P.load()
    users = _users(cut)
    hist = ev.filter(pl.col("day") < cut)
    uh = hist.join(users, on="user_id", how="semi")
    wh = hist.filter((pl.col("day") >= cut - 56) & ~pl.col("day").is_between(*SALE))
    item = it.select("product_id", pl.when(pl.col("cat") == ">>").then(None).otherwise(pl.col("cat")).alias("cat"), "brand", "price")

    # ---------------- repeat: statistik user-item
    ui = uh.group_by("user_id", "product_id").agg(
        pl.col("day").max().alias("last"), pl.col("day").min().alias("first"), pl.len().alias("n"),
        pl.col("day").n_unique().alias("ndays"), pl.col("cart").sum().alias("carts"), pl.col("buy").sum().alias("buys"),
        pl.col("day").filter(pl.col("cart") == 1).max().alias("lcart"), pl.col("day").filter(pl.col("buy") == 1).max().alias("lbuy"),
        (pl.col("day") >= cut - 7).sum().alias("n7"))
    ui = ui.with_columns((cut - 1 - pl.col("last")).alias("age"))

    # ---------------- statistik item (share per jendela, tahan pergeseran volume)
    def share(df, w, col, name):
        x = df.filter(pl.col("day") >= cut - w)
        tot = max(int(x[col].sum()) if col != "_n" else x.height, 1)
        g = x.group_by("product_id").agg((pl.col(col).sum() if col != "_n" else pl.len()).alias(name))
        return g.with_columns((pl.col(name) / tot * 1e4).cast(pl.Float32))
    ist = None
    for w in (1, 3, 7, 14, 28):
        g = share(wh, w, "buy", f"ib{w}")
        ist = g if ist is None else ist.join(g, on="product_id", how="full", coalesce=True)
    for w in (3, 7):
        ist = ist.join(share(wh, w, "_n", f"ic{w}"), on="product_id", how="full", coalesce=True)
    ist = ist.join(share(wh, 7, "cart", "ik7"), on="product_id", how="full", coalesce=True)
    ist = ist.join(hist.group_by("product_id").agg((cut - pl.col("day").min()).alias("iage")), on="product_id", how="left")
    ist = ist.fill_null(0)

    # ---------------- co-visit same-day (CV) dan klik->beli same-day (CB) di jendela 56 hari
    td = wh.select("user_id", "day", "product_id", "buy").unique(["user_id", "day", "product_id"])
    td = td.with_columns(pl.len().over("user_id", "day").alias("k")).filter(pl.col("k") <= 40).drop("k")
    deg = td.group_by("product_id").agg(pl.col("user_id").n_unique().alias("deg"))
    cv = (td.select("user_id", "day", pl.col("product_id").alias("i"))
            .join(td.select("user_id", "day", pl.col("product_id").alias("j")), on=["user_id", "day"])
            .filter(pl.col("i") != pl.col("j")).group_by("i", "j").agg(pl.col("user_id").n_unique().alias("c")))
    cb = (td.select("user_id", "day", pl.col("product_id").alias("i"))
            .join(td.filter(pl.col("buy") == 1).select("user_id", "day", pl.col("product_id").alias("j")), on=["user_id", "day"])
            .filter(pl.col("i") != pl.col("j")).group_by("i", "j").agg(pl.col("user_id").n_unique().alias("c")))

    def norm(m, k=100):
        return (m.join(deg.rename({"product_id": "i"}), on="i")
                 .with_columns((pl.col("c") / (pl.col("deg") + 10)).cast(pl.Float32).alias("p"))
                 .sort(["i", "p"], descending=[False, True]).group_by("i", maintain_order=True).head(k).select("i", "j", "p"))
    cv, cb = norm(cv), norm(cb)
    del td; gc.collect()

    # ---------------- pemicu: item user dalam 56 hari, maks 50 terbaru
    trig = (ui.filter(pl.col("age") <= 56).sort(["user_id", "last"], descending=[False, True])
              .group_by("user_id", maintain_order=True).head(50)
              .select("user_id", pl.col("product_id").alias("i"), "age", ((pl.col("carts") + pl.col("buys")) > 0).alias("cartb")))
    trig = trig.with_columns(pl.coalesce([pl.when(pl.col("age").is_between(a, b)).then(pl.lit(k)) for k, (a, b) in enumerate(AGEB)]).alias("ab"))

    def tfeat(M, name):
        x = trig.join(M, on="i").rename({"j": "product_id"})
        g = x.group_by("user_id", "product_id").agg(
            *[pl.col("p").filter(pl.col("ab") == k).sum().alias(f"{name}_a{k}") for k in range(len(AGEB))],
            pl.col("p").filter(pl.col("cartb")).sum().alias(f"{name}_cart"),
            pl.col("p").max().alias(f"{name}_max"), pl.len().alias(f"{name}_nt"),
            (pl.col("p") / (1 + pl.col("age"))).sum().alias(f"{name}_dec"))
        return g
    tcv, tcb = tfeat(cv, "cv"), tfeat(cb, "cb")
    del cv, cb; gc.collect()

    # ---------------- afinitas kategori / brand user
    uhi = uh.join(item, on="product_id", how="left").with_columns((1.0 / (1 + (cut - 1 - pl.col("day")) / 7.0)).alias("w"))
    ucat = (uhi.filter(pl.col("cat").is_not_null()).group_by("user_id", "cat").agg(pl.col("w").sum().alias("w"))
               .with_columns((pl.col("w") / pl.col("w").sum().over("user_id")).cast(pl.Float32).alias("ucat")).drop("w"))
    ubr = (uhi.filter(pl.col("brand").is_not_null()).group_by("user_id", "brand").agg(pl.col("w").sum().alias("w"))
              .with_columns((pl.col("w") / pl.col("w").sum().over("user_id")).cast(pl.Float32).alias("ubr")).drop("w"))
    uprice = uhi.group_by("user_id").agg(pl.col("price").log().median().alias("ulp"))
    # popularitas dalam kategori/brand (beli 14 hari)
    ib14 = wh.filter((pl.col("day") >= cut - 14) & (pl.col("buy") == 1)).group_by("product_id").len().join(item, on="product_id")
    catpop = ib14.filter(pl.col("cat").is_not_null()).with_columns(pl.col("len").rank("ordinal", descending=True).over("cat").alias("crk"))
    brpop = ib14.filter(pl.col("brand").is_not_null()).with_columns(pl.col("len").rank("ordinal", descending=True).over("brand").alias("brk"))

    # ---------------- kandidat
    hc = (ui.sort(["user_id", "last"], descending=[False, True]).group_by("user_id", maintain_order=True).head(150)
            .select("user_id", "product_id"))

    def topk(g, col, k):
        return (g.sort(["user_id", col], descending=[False, True]).group_by("user_id", maintain_order=True).head(k)
                 .select("user_id", "product_id"))
    c_cv = topk(tcv, "cv_dec", 200)
    c_cb = topk(tcb, "cb_dec", 100)
    gp = ist.sort("ib7", descending=True).head(300).select("product_id")
    c_gp = users.join(gp, how="cross")
    topc = ucat.sort(["user_id", "ucat"], descending=[False, True]).group_by("user_id", maintain_order=True).head(3)
    c_cat = topc.join(catpop.filter(pl.col("crk") <= 40).select("cat", "product_id"), on="cat").select("user_id", "product_id")
    topb = ubr.sort(["user_id", "ubr"], descending=[False, True]).group_by("user_id", maintain_order=True).head(2)
    c_br = topb.join(brpop.filter(pl.col("brk") <= 20).select("brand", "product_id"), on="brand").select("user_id", "product_id")
    cand = pl.concat([hc, c_cv, c_cb, c_gp, c_cat, c_br]).unique()

    # ---------------- fitur
    f = (cand.join(ui.select("user_id", "product_id", "age", "n", "ndays", "carts", "buys", "lcart", "lbuy", "n7", "first"),
                   on=["user_id", "product_id"], how="left")
             .with_columns(pl.col("age").is_not_null().cast(pl.Int8).alias("is_rep")))
    f = f.with_columns(
        (1.0 / (1 + pl.col("age"))).fill_null(0).alias("r_inv_age"),
        pl.col("age").log1p().fill_null(0).alias("r_log_age"),
        pl.col("n").log1p().fill_null(0).alias("r_log_n"),
        pl.col("ndays").log1p().fill_null(0).alias("r_log_days"),
        pl.col("n7").log1p().fill_null(0).alias("r_log_n7"),
        (pl.col("lcart").is_not_null() & (pl.col("lbuy").is_null() | (pl.col("lbuy") < pl.col("lcart")))).cast(pl.Float32).alias("r_pend"),
        (1.0 / (1 + cut - 1 - pl.col("lcart"))).fill_null(0).alias("r_inv_cart"),
        (pl.col("buys") > 0).cast(pl.Float32).fill_null(0).alias("r_bought"),
        (1.0 / (1 + cut - 1 - pl.col("lbuy"))).fill_null(0).alias("r_inv_buy"),
        ((cut - 1 - pl.col("first")) - pl.col("age")).log1p().fill_null(0).alias("r_log_span"),
    ).drop("age", "n", "ndays", "carts", "buys", "lcart", "lbuy", "n7", "first")
    f = f.join(tcv, on=["user_id", "product_id"], how="left").join(tcb, on=["user_id", "product_id"], how="left")
    f = f.join(ist, on="product_id", how="left").join(item, on="product_id", how="left")
    f = (f.join(ucat, on=["user_id", "cat"], how="left").join(ubr, on=["user_id", "brand"], how="left").join(uprice, on="user_id", how="left")
          .join(catpop.select("product_id", "crk"), on="product_id", how="left").join(brpop.select("product_id", "brk"), on="product_id", how="left"))
    f = f.with_columns(
        (pl.col("price").log() - pl.col("ulp")).abs().fill_null(2.0).alias("p_dist"),
        (1.0 / pl.col("crk")).fill_null(0).alias("cat_inv_rk"),
        (1.0 / pl.col("brk")).fill_null(0).alias("br_inv_rk"),
        pl.col("iage").log1p().alias("i_log_age"),
    ).drop("cat", "brand", "price", "ulp", "crk", "brk", "iage")
    # statistik user (masuk kepala repeat sebagai geseran)
    us = uh.group_by("user_id").agg(pl.len().log1p().alias("u_log_n"), (cut - 1 - pl.col("day").max()).log1p().alias("u_log_age"),
                                    (pl.col("buy").sum() > 0).cast(pl.Float32).alias("u_bought"),
                                    pl.col("product_id").n_unique().log1p().alias("u_log_items"),
                                    (pl.col("day") >= cut - 7).sum().log1p().alias("u_log_n7"))
    f = f.join(us, on="user_id", how="left")
    lg = [c for c in f.columns if c.startswith(("ib", "ic", "ik"))]
    f = f.with_columns([pl.col(c).log1p() for c in lg] + [pl.col(c).log1p() for c in f.columns if c.endswith("_nt")])
    feats = [c for c in f.columns if c not in ("user_id", "product_id")]
    f = f.with_columns([pl.col(c).fill_null(0).cast(pl.Float32) for c in feats])
    if cut != P.TEST_CUT:
        tv = (ev.filter((pl.col("day") >= cut) & (pl.col("day") < cut + 7) & (pl.col("buy") == 1))
                .group_by("user_id", "product_id").agg((pl.col("day").min() - cut).cast(pl.Int8).alias("tday"))
                .join(P.week_target(cut), on=["user_id", "product_id"], how="semi")
                .with_columns(pl.lit(1, pl.Int8).alias("y")))
        f = f.join(tv, on=["user_id", "product_id"], how="left").with_columns(pl.col("y").fill_null(0), pl.col("tday").fill_null(-1))
    f.write_parquet(P.CACHE / f"v8_{cut}.parquet")
    msg = f"build {cut}: {f.height:,} baris, {f['user_id'].n_unique():,} user, {len(feats)} fitur, {f.height/max(f['user_id'].n_unique(),1):.0f} kand/user"
    if cut != P.TEST_CUT:
        msg += f" | cand recall {f['y'].sum()/P.week_target(cut).height:.4f}"
    print(msg + f" [{time.time()-t0:.0f}s]", flush=True)


# ============================================================ TENSOR
USER_F = ["u_log_n", "u_log_age", "u_bought", "u_log_items", "u_log_n7"]


class Cut:
    def __init__(self, cut, mu=None, sd=None, daywt=0.0):
        df = pl.read_parquet(P.CACHE / f"v8_{cut}.parquet").sort("user_id")
        self.cut = cut
        self.feats = [c for c in df.columns if c not in ("user_id", "product_id", "y", "tday", "is_rep") + tuple(USER_F)]
        X = df.select(self.feats).to_numpy().astype(np.float32)
        U = df.select(USER_F).to_numpy().astype(np.float32)
        if mu is None:
            mu, sd = X.mean(0), X.std(0) + 1e-6
        self.mu, self.sd = mu, sd
        X = (X - mu) / sd
        uid = df["user_id"].to_numpy()
        _, start, cnt = np.unique(uid, return_index=True, return_counts=True)
        nU, C = len(start), int(cnt.max())
        pos = np.arange(len(df)) - np.repeat(start, cnt)
        row = np.repeat(np.arange(nU), cnt)
        self.users = uid[start]
        self.X = torch.zeros(nU, C, X.shape[1], dtype=torch.float16)
        self.X[row, pos] = torch.from_numpy(X).half()
        self.R = torch.zeros(nU, C, dtype=torch.float16); self.R[row, pos] = torch.from_numpy(df["is_rep"].to_numpy().astype(np.float32)).half()
        self.M = torch.zeros(nU, C, dtype=torch.bool); self.M[row, pos] = True
        Ux = U[start]
        self.U = torch.from_numpy((Ux - Ux.mean(0)) / (Ux.std(0) + 1e-6))
        self.pid = np.zeros((nU, C), dtype=np.int32); self.pid[row, pos] = df["product_id"].to_numpy()
        if "y" in df.columns:
            self.Y = torch.zeros(nU, C, dtype=torch.bool); self.Y[row, pos] = torch.from_numpy(df["y"].to_numpy().astype(bool))
            w = np.where(df["y"].to_numpy() == 1, np.exp(-daywt * np.clip(df["tday"].to_numpy(), 0, 6) / 6.0), 0.0).astype(np.float32)
            self.W = torch.zeros(nU, C, dtype=torch.float16); self.W[row, pos] = torch.from_numpy(w).half()
            self.ntot = P.week_target(cut).height
        self.nF = X.shape[1]
        del df, X; gc.collect()

    def to(self, dev):
        for k in ("X", "R", "M", "U", "Y", "W"):
            if hasattr(self, k):
                setattr(self, k, getattr(self, k).to(dev))
        return self


class Lin(torch.nn.Module):
    def __init__(self, nF, nU):
        super().__init__()
        self.we = torch.nn.Parameter(torch.zeros(nF))
        self.wr = torch.nn.Parameter(torch.zeros(nF))
        self.vu = torch.nn.Parameter(torch.zeros(nU))
        self.br = torch.nn.Parameter(torch.zeros(1))

    def forward(self, X, R, U, chunk=None):
        X = X.float(); R = R.float()
        se = X @ self.we
        sr = X @ self.wr + (U @ self.vu)[:, None] + self.br
        return R * sr + (1 - R) * se

    def vec(self):
        return torch.cat([p.detach().flatten() for p in (self.we, self.wr, self.vu, self.br)])

    def load_vec(self, v):
        i = 0
        for p in (self.we, self.wr, self.vu, self.br):
            n = p.numel(); p.data.copy_(v[i:i + n].view_as(p)); i += n


class Mlp(torch.nn.Module):
    """MLP kecil: [fitur, fitur user, is_rep] -> h -> skor. CMA-ES hanya menyetel lapisan terakhir."""
    def __init__(self, nF, nU, h=64, drop=0.1):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(nF + nU + 1, h), torch.nn.GELU(), torch.nn.Dropout(drop),
                                       torch.nn.Linear(h, h), torch.nn.GELU())
        self.out = torch.nn.Linear(h, 1)

    def forward(self, X, R, U):
        B, C, _ = X.shape
        z = torch.cat([X.float(), U[:, None, :].expand(B, C, U.shape[1]).float(), R.float()[..., None]], -1)
        return self.out(self.net(z)).squeeze(-1)

    def vec(self):
        return torch.cat([self.out.weight.detach().flatten(), self.out.bias.detach()])

    def load_vec(self, v):
        n = self.out.weight.numel()
        self.out.weight.data.copy_(v[:n].view_as(self.out.weight)); self.out.bias.data.copy_(v[n:])


def scores(model, c, bs=1024):
    out = []
    model.eval()
    with torch.no_grad():
        for s in range(0, c.X.shape[0], bs):
            sc = model(c.X[s:s + bs].to(DEV), c.R[s:s + bs].to(DEV), c.U[s:s + bs].to(DEV))
            out.append(sc.masked_fill(~c.M[s:s + bs].to(DEV), -1e9))
    return torch.cat(out)


def recall(model, c):
    sc = scores(model, c)
    top = sc.topk(TOPN, dim=1).indices
    return c.Y.to(DEV).gather(1, top).sum().item() / c.ntot


def fit_listwise(model, cuts, epochs=30, lr=0.05, bs=1024, wd=1e-4, cutw=None):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    cutw = cutw or [1.0] * len(cuts)
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for c, cw in zip(cuts, cutw):
            perm = torch.randperm(c.X.shape[0])
            for s in range(0, len(perm), bs):
                ix = perm[s:s + bs]
                Y = c.Y[ix].to(DEV)
                keep = Y.any(1)
                if keep.sum() == 0:
                    continue
                sc = model(c.X[ix].to(DEV), c.R[ix].to(DEV), c.U[ix].to(DEV)).masked_fill(~c.M[ix].to(DEV), -1e9)
                lp = torch.log_softmax(sc[keep], 1)
                Yk = c.W[ix].to(DEV)[keep].float()
                loss = -(lp * Yk).sum() / Yk.sum() * cw
                opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item()
    return model


def fit_cma(model, cuts, trials, sigma=0.05, seed=0):
    """Setel vektor bobot langsung ke recall@30 rata-rata di cut latih (Optuna CMA-ES, diinisialisasi dari listwise)."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    v0 = model.vec().cpu().numpy()
    scale = np.abs(v0).mean() + 1e-3
    obj_val = lambda: float(np.mean([recall(model, c) for c in cuts]))
    base = obj_val()

    def obj(tr):
        d = np.array([tr.suggest_float(f"x{i}", -3, 3) for i in range(len(v0))], dtype=np.float32)
        model.load_vec(torch.from_numpy(v0 + d * sigma * scale).to(DEV))
        return obj_val()
    sampler = optuna.samplers.CmaEsSampler(x0={f"x{i}": 0.0 for i in range(len(v0))}, sigma0=1.0, seed=seed)
    st = optuna.create_study(direction="maximize", sampler=sampler)
    st.optimize(obj, n_trials=trials)
    best = st.best_value
    if best > base:
        d = np.array([st.best_params[f"x{i}"] for i in range(len(v0))], dtype=np.float32)
        model.load_vec(torch.from_numpy(v0 + d * sigma * scale).to(DEV))
    else:
        model.load_vec(torch.from_numpy(v0).to(DEV))
    return base, max(best, base)


def save_pred(model, c, name):
    sc = scores(model, c).cpu().numpy()
    k = min(300, sc.shape[1])
    idx = np.argsort(-sc, 1)[:, :k]
    s = np.take_along_axis(sc, idx, 1); p = np.take_along_axis(c.pid, idx, 1)
    ok = s > -1e8
    df = pl.DataFrame({"user_id": np.repeat(c.users, k)[ok.ravel()].astype(np.int32), "product_id": p.ravel()[ok.ravel()],
                       "s": s.ravel()[ok.ravel()].astype(np.float32)})
    df.write_parquet(P.CACHE / f"v8p_{name}_{c.cut}.parquet")
    return df


def run(val_cut, trials, epochs, tag, model="lin", recent=0, decay=0.0, lr=None, hid=64, drop=0.1, seed=0, daywt=0.0, daily=False):
    pool = list(range(48, 79)) if daily else CUTS_ALL
    tr_cuts = [c for c in pool if c + 7 <= val_cut]
    if recent:
        tr_cuts = tr_cuts[-recent:]
    t0 = time.time()
    trs = [Cut(tr_cuts[-1], daywt=daywt)]
    mu, sd = trs[0].mu, trs[0].sd
    trs += [Cut(c, mu, sd, daywt=daywt) for c in tr_cuts[:-1]]
    va = Cut(val_cut, mu, sd)
    for c in ([va] if daily else trs + [va]):
        c.to(DEV)
    print(f"[{tag}] cut {val_cut}: latih {tr_cuts} | {va.nF} fitur | muat {time.time()-t0:.0f}s", flush=True)
    torch.manual_seed(seed)
    m = (Lin(va.nF, len(USER_F)) if model == "lin" else Mlp(va.nF, len(USER_F), hid, drop)).to(DEV)
    # trs[0] = cut latih terbaru; bobot per cut = exp(-decay * (cut_terbaru - cut)/7)
    cw = [float(np.exp(-decay * (trs[0].cut - c.cut) / 7)) for c in trs]
    fit_listwise(m, trs, epochs=epochs, lr=lr or (0.05 if model == "lin" else 0.003), cutw=cw)
    r_tr = np.mean([recall(m, c) for c in trs]) if hasattr(trs[0], "Y") else float("nan")
    r_va = recall(m, va) if hasattr(va, "Y") else float("nan")
    print(f"   listwise: latih {r_tr:.4f} | val {r_va:.4f} [{time.time()-t0:.0f}s]", flush=True)
    save_pred(m, va, f"{tag}lw")
    if trials:
        b0, b1 = fit_cma(m, trs, trials)
        r_va2 = recall(m, va) if hasattr(va, "Y") else float("nan")
        print(f"   CMA-ES {trials}: latih {b0:.4f} -> {b1:.4f} | val {r_va2:.4f} [{time.time()-t0:.0f}s]", flush=True)
        save_pred(m, va, f"{tag}cma")
    if model == "lin":
        w = {"feats": va.feats, "we": m.we.detach().cpu().tolist(), "wr": m.wr.detach().cpu().tolist()}
        (P.OUT_DIR / f"v8_{tag}_{val_cut}_weights.json").write_text(json.dumps(w))
    del trs, va; gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("cuts", nargs="?", default="")
    ap.add_argument("--val", default="71,78")
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--tag", default="s1")
    ap.add_argument("--model", default="lin")
    ap.add_argument("--recent", type=int, default=0)
    ap.add_argument("--decay", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--hid", type=int, default=64)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--daywt", type=float, default=0.0)
    ap.add_argument("--daily", action="store_true")
    a = ap.parse_args()
    if a.cmd == "build":
        for c in [int(x) for x in a.cuts.split(",")]:
            build(c); gc.collect()
    elif a.cmd == "fit":
        for vc in [int(x) for x in a.val.split(",")]:
            run(vc, a.trials, a.epochs, a.tag, a.model, a.recent, a.decay, a.lr, a.hid, a.drop, a.seed, a.daywt, a.daily)
