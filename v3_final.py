"""Submission final dari blend RRF skor test.

python v3_final.py --out submission_blend.csv cache/v1_test_scores.parquet:s_lgb@1 cache/v3k_test_scores.parquet:score@1
Format spec: file:kolom@bobot (skor lebih besar = lebih baik). RRF: sum w / (K + rank).
"""
import argparse
import polars as pl
import v2_pipeline as P

K_RRF = 20
ap = argparse.ArgumentParser()
ap.add_argument("specs", nargs="+")
ap.add_argument("--out", required=True)
a = ap.parse_args()

users = P.sub_users()
d = None
for i, spec in enumerate(a.specs):
    path, rest = spec.split(":")
    col, w = (rest.split("@") + ["1"])[:2]
    x = (pl.read_parquet(path, columns=["user_id", "product_id", col])
           .with_columns((float(w) / (K_RRF + pl.col(col).rank("ordinal", descending=True).over("user_id"))).alias(f"r{i}"))
           .drop(col))
    d = x if d is None else d.join(x, on=["user_id", "product_id"], how="full", coalesce=True)
rc = [c for c in d.columns if c.startswith("r")]
d = d.with_columns(pl.sum_horizontal([pl.col(c).fill_null(0) for c in rc]).alias("score"))
top = (d.select("user_id", "product_id", "score").sort(["score", "product_id"], descending=[True, False])
         .group_by("user_id", maintain_order=True).head(P.TOP_N))

ev, _ = P.load()
fill = (ev.filter((pl.col("day") >= P.TEST_CUT - 7) & (pl.col("buy") == 1)).group_by("product_id").len()
          .sort(["len", "product_id"], descending=[True, False]).head(P.TOP_N * 2)["product_id"].to_list())
lists = dict(top.group_by("user_id", maintain_order=True).agg(pl.col("product_id")).iter_rows())
rows = []
for u in users.to_list():
    rec = list(dict.fromkeys(lists.get(u, [])))
    for p in fill:
        if len(rec) >= P.TOP_N:
            break
        if p not in rec:
            rec.append(p)
    rows.append((u, ",".join(map(str, rec[:P.TOP_N]))))
out = pl.DataFrame(rows, schema=["user_id", "item_ids"], orient="row")
lens = out["item_ids"].str.split(",").list.len()
assert out.height == users.len() and out["user_id"].n_unique() == users.len()
assert lens.max() == P.TOP_N and lens.min() == P.TOP_N
# sanity: integer, unik, semua ID ada di katalog, semua user sample_submission ada
_, items = P.load()
ids = out.select(pl.col("item_ids").str.split(",")).explode("item_ids")["item_ids"].cast(pl.Int64)
assert ids.null_count() == 0
n_out = (~ids.is_in(items["product_id"].cast(pl.Int64).implode())).sum()
print(f"ID di luar item.csv: {n_out} (boleh, selama ID itu ada di event)")
assert (out["item_ids"].str.split(",").list.unique().list.len() == P.TOP_N).all(), "ada duplikat"
assert set(out["user_id"].to_list()) == set(users.to_list())
out.write_csv(P.OUT_DIR / a.out)
print(f"Tersimpan output/{a.out} | {out.height} user | semua 30 item")
