#!/bin/sh
# v9: BCE + rank-gauss (4 seed) val & test, + x_rank test. Setelah antrean BCE.
cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until [ -f output/logs/v9_bce.done ]; do sleep 30; done
F=".venv/bin/python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --loss bce --norm rank"
for s in 0 1 2 3; do $F --val 71,78 --tag rb$s --seed $s > output/logs/v9_rb$s.log 2>&1; done
for s in 0 1 2 3; do $F --val 85 --tag rb$s --seed $s > output/logs/v9_rb${s}_85.log 2>&1; done
.venv/bin/python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --norm rank --val 85 --tag x_rank > output/logs/v9_x_rank_85.log 2>&1
touch output/logs/v9_rb.done
