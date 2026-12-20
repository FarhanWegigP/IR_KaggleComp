"""Bangun frame v4 untuk submission (train 71,74,78 + test 85) dan blok fiturnya."""
import time
import v2_pipeline as P
import v4_lib as L
import v4_blocks  # noqa
t = time.time()
for c in L.TRAIN_CUTS[P.TEST_CUT]:
    tr = L.train_frame("v4", [c])
    L.add_blocks(tr.select("user_id", "product_id"), ["ctrans", "mom", "uprof"], "tr", c)
    print(f"train {c} siap ({time.time()-t:.0f}s)", flush=True)
te = L.eval_frame("v4", P.TEST_CUT)
L.add_blocks(te.select("user_id", "product_id"), ["ctrans", "mom", "uprof"], "test", P.TEST_CUT)
print(f"test siap: {te.height:,} baris ({time.time()-t:.0f}s)", flush=True)
