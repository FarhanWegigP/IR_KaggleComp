# ulangi run seed yang gagal karena VRAM
cd /root/IR_KaggleComp
while :; do
  for f in output/logs/scale_r0*s*.log output/logs/scale_scs*.log; do
    grep -q "exit [1-9]" $f || continue
    tag=$(basename $f .log); tag=${tag#scale_}; cfg=$(grep "^$tag	" output/logs/seed_cfg.tsv | cut -f2); [ -z "$cfg" ] && continue
    [ "$(pgrep -fc 'python v9_gbdt.py')" -ge 4 ] && continue
    [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 5000 ] && continue
    OMP_NUM_THREADS=4 POLARS_MAX_THREADS=4 .venv/bin/python v9_gbdt.py --algo xgb --obj rank --pfx v8 --neg 0.2 --addf r,te --val 78,71 $cfg --tag $tag > $f 2>&1 </dev/null
    echo "$tag exit $?" >> $f
  done
  [ "$(wc -l < output/logs/seed_done.txt 2>/dev/null || echo 0)" -ge 2 ] && ! grep -lq "exit [1-9]" output/logs/scale_r0*s*.log output/logs/scale_scs*.log && break
  sleep 20
done
