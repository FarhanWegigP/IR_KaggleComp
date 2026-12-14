# 8 seed: r09 vs sc (setelan FINAL8) vs r02
cd /root/IR_KaggleComp; mkdir -p output/logs/seedclaim
while IFS=$'\t' read -r tag cfg; do
  mkdir output/logs/seedclaim/$tag 2>/dev/null || continue
  while [ "$(pgrep -fc 'python v9_gbdt.py')" -ge 4 ]; do sleep $((8 + RANDOM % 8)); done
  OMP_NUM_THREADS=4 POLARS_MAX_THREADS=4 .venv/bin/python v9_gbdt.py --algo xgb --obj rank --pfx v8 --neg 0.2 --addf r,te --val 78,71 $cfg --tag $tag > output/logs/scale_$tag.log 2>&1 </dev/null
  echo "$tag exit $?" >> output/logs/scale_$tag.log
done < output/logs/seed_cfg.tsv
echo selesai >> output/logs/seed_done.txt
