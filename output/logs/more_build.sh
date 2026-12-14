cd /root/IR_KaggleComp; export OMP_NUM_THREADS=4 POLARS_MAX_THREADS=4
D=51,52,54,55,56,58,59,61,62,63,65,66,68,69,70,72,73,75,76,77
.venv/bin/python v9_te.py $D > output/logs/more_te.log 2>&1
RP_BETA=0.3 RP_SUF=r .venv/bin/python v9_rp3.py feats $D > output/logs/more_rp.log 2>&1
while [ ! -f output/logs/xstale.ok ]; do sleep 10; done
.venv/bin/python v9_xstale.py $D > output/logs/more_x.log 2>&1
echo done > output/logs/more_build.done
