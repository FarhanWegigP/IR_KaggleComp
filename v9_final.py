"""v9: bangun submission test (cut 85) dari resep blend yang sama dengan v9_blend.py.
Pakai: python v9_final.py NAMA_OUT "spec;spec"   (spec seperti v9_blend: file@bobot, -komponen)
Selalu cek dulu rekonstruksi FINAL6 (overlap harus ~1,0)."""
import sys, numpy as np, polars as pl
import v2_pipeline as P, v4_lib as L

C = 85
S = lambda n, col="s", w=1: (f"cache/{n}_{C}.parquet", col, w)


def final6():
    ens = L.rrf([S(f"v6p_{m}") for m in ("h11", "g12", "g5", "g4a")], k=20)
    return {"v1": ("cache/v1_test_scores.parquet", "s_lgb", 3), "e1b": S("v4p_e1_xgbbin"), "e1x": S("v4p_e1_xgb"),
            "e3b": S("v4p_e3_xgbbin"), "e3x": S("v4p_e3_xgb"), "e5": S("v4p_e5_lgbnn"), "nwb": (ens, "s", 2),
            "f2c": S("v4p_v8f2c_xgbbin", w=2), "h1x": S("v4p_h1_xgb", w=2), "mens": S("v8p_mens", w=8),
            "c1": S("v8p_c1ens", w=16), "w1": S("v8p_w1ens", w=16)}


def overlap(a, b):
    m = a.join(b, on="user_id")
    return np.mean([len(set(x.split(",")) & set(y.split(","))) / 30 for x, y in zip(m["item_ids"], m["item_ids_right"])])


def make(d, out):
    users = P.sub_users()
    sc = L.rrf(list(d.values()), k=20).join(pl.DataFrame({"user_id": users}), on="user_id", how="semi")
    return L.write_sub(sc, out)


# file ensemble seed yang belum ada di cut 85
if not (P.CACHE / f"v8p_wbens_{C}.parquet").exists():
    L.rrf([S(f"v8p_wb{s}lw") for s in range(4)], k=20).write_parquet(P.CACHE / f"v8p_wbens_{C}.parquet")

f6 = pl.read_csv("output/subs/FINAL6_f4_c1x16_w1x16_val0.4271.csv")
p = make(final6(), "_chk_final6")
print("rekonstruksi FINAL6 overlap:", round(overlap(pl.read_csv(p), f6), 4))
if len(sys.argv) > 2:
    d = final6()
    for s in sys.argv[2].split(";"):
        if s.startswith("-"):
            d.pop(s[1:])
        else:
            f, w = s.split("@"); d[f] = S(f, w=float(w))
    p = make(d, sys.argv[1])
    a = pl.read_csv(p)
    print("Tersimpan", p, "| user", a.height, "| overlap dg FINAL6", round(overlap(a, f6), 4),
          "| min item/user", a["item_ids"].str.split(",").list.len().min())
