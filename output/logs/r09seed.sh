# seed tambahan r09 -> pembanding adil utk scens (4 seed)
cd /root/IR_KaggleComp
while [ "$(pgrep -fc 'python v9_gbdt.py')" -ge 3 ]; do sleep 10; done
for s in 1 2 3; do
 OMP_NUM_THREADS=4 POLARS_MAX_THREADS=4 .venv/bin/python v9_gbdt.py --algo xgb --obj rank --pfx v8 --depth 6 --trees 1000 --lr 0.05 --mcw 100 --pairs 30 --col 0.3 --ncut 5 --neg 0.2 --addf r,te --val 78,71 --seed $s --tag r09s$s > output/logs/scale_r09s$s.log 2>&1 </dev/null
 echo "r09s$s exit $?" >> output/logs/scale_r09s$s.log
done
