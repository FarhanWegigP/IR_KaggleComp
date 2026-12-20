#!/bin/sh
# v9 loop: seed ensemble rank-gauss (listwise) di v8, val + test. Setelah antrean gw.
cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until [ -f output/logs/v9_gw.done ]; do sleep 30; done
F=".venv/bin/python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --norm rank"
for s in 1 2 3; do $F --val 71,78 --tag rk$s --seed $s > output/logs/v9_rk$s.log 2>&1; done
for s in 1 2 3; do $F --val 85 --tag rk$s --seed $s > output/logs/v9_rk${s}_85.log 2>&1; done
touch output/logs/v9_rk.done
