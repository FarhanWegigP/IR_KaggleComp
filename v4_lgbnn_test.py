"""Skor test lgbnn (LightGBM lambdarank_norm=False, varian terbaik ablation v3k) untuk blend dengan DCN.

Sama persis dengan validasi di v3_exp.py ('lgbnn'): fitur cache v3k apa adanya, train R.TRAIN_CUTS[85] = [71, 74, 78].
python v4_lgbnn_test.py  -> cache/v3k_lgbnn_test_scores.parquet (user_id, product_id, s_lgbnn)
"""
import time
import numpy as np
import polars as pl
import pyarrow.parquet as pq
import v2_pipeline as P
import v3_run as R
import v3_exp as E

T = time.time()
tr = E.load_train(R.TRAIN_CUTS[P.TEST_CUT], tag="v3k")
feats = R.feat_cols(tr)
print(f"train {tr.height:,} baris ({int(tr['y'].sum()):,} pos) | {len(feats)} fitur", flush=True)
m = R.fit_lgb(tr, feats, norm=False)
del tr
print(f"fit selesai {time.time()-T:.0f}s", flush=True)
outs = []
pf = pq.ParquetFile(P.CACHE / "v3k_test_85.parquet")
for b in pf.iter_batches(batch_size=1_000_000, columns=["user_id", "product_id"] + feats):
    df = pl.from_arrow(b)
    s = m.predict(df.select(feats).to_numpy().astype(np.float32))
    outs.append(df.select("user_id", "product_id").with_columns(pl.Series("s_lgbnn", s.astype(np.float32))))
out = pl.concat(outs)
assert out["user_id"].n_unique() == P.sub_users().len()
out.write_parquet(P.CACHE / "v3k_lgbnn_test_scores.parquet")
print(f"tersimpan cache/v3k_lgbnn_test_scores.parquet ({out.height:,} baris) | {time.time()-T:.0f}s")
