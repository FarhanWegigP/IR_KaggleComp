"""Skor v1 (pipeline v2 = notebook v1, LGB) untuk user test, untuk blend RRF dengan v3k.
Train cuts [64, 71, 78] -> prediksi cut 85. Output: cache/v1_test_scores.parquet (user_id, product_id, s_lgb).
"""
import time
import polars as pl
import v2_pipeline as P

T = time.time()
tr = P.train_frame([64, 71, 78])
feats = [c for c in tr.columns if c not in P.EXCLUDE]
te = P.build(P.TEST_CUT, P.sub_users(), "test")
m = P.fit_lgb(tr, feats)
te = te.with_columns(pl.Series("s_lgb", P.predict(m, te, feats)))
te.select("user_id", "product_id", "s_lgb").write_parquet(P.CACHE / "v1_test_scores.parquet")
print(f"v1 test scores: {te.height:,} baris | {time.time()-T:.0f}s")
