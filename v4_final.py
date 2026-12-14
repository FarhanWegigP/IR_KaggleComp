"""Blend RRF (K=20) prediksi test -> output/subs/{out}.csv.

python v4_final.py OUT  path:kolom@bobot ...
Contoh: python v4_final.py final_v1_e1_e2 cache/v1_test_scores.parquet:s_lgb@2 cache/v4p_e1_xgbbin_85.parquet:s@1 ...
"""
import sys
import polars as pl
import v2_pipeline as P
import v4_lib as L

out, specs = sys.argv[1], []
for s in sys.argv[2:]:
    path, rest = s.split(":")
    col, w = (rest.split("@") + ["1"])[:2]
    specs.append((path, col, float(w)))
users = P.sub_users()
sc = L.rrf(specs, k=20).join(pl.DataFrame({"user_id": users}), on="user_id", how="semi")
print(f"{sc['user_id'].n_unique():,} user test punya skor dari blend")
print("Tersimpan", L.write_sub(sc, out))
