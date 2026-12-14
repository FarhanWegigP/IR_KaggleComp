cd /root/IR_KaggleComp; export OMP_NUM_THREADS=4 POLARS_MAX_THREADS=4
D=51,52,54,55,56,58,59,61,62,63,65,66,68,69,70,72,73,75,76,77
.venv/bin/python v9_xstale.py check 71 > output/logs/xstale_check2.log 2>&1
for k in 1 2 3 4; do
  .venv/bin/python v9_xstale.py $D > output/logs/more_x.log 2>&1 && break
  sleep 120
done
ok=1; for c in ${D//,/ }; do for s in x r te; do [ -f cache/v8${s}_$c.parquet ] || ok=0; done; done
[ $ok = 1 ] && echo done > output/logs/more_build.done || echo "Error build tidak lengkap" >> output/logs/more_x.log
