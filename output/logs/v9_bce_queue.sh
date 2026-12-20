#!/bin/sh
# v9 lanjutan: c1 & w1 versi BCE (4 seed) + prediksi test 85 + GBDT test 85. Mulai setelah antrean swap selesai.
cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until [ -f output/logs/v9_swap.done ]; do sleep 30; done
F=".venv/bin/python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --loss bce"
for s in 1 2 3; do $F --val 71,78 --tag xbs$s --seed $s > output/logs/v9_xbs$s.log 2>&1; done
for s in 0 1 2 3; do V8PFX=v8w $F --val 71,78 --tag wb$s --seed $s > output/logs/v9_wb$s.log 2>&1; done
$F --val 85 --tag x_bce --seed 0 > output/logs/v9_x_bce_85.log 2>&1
for s in 1 2 3; do $F --val 85 --tag xbs$s --seed $s > output/logs/v9_xbs${s}_85.log 2>&1; done
for s in 0 1 2 3; do V8PFX=v8w $F --val 85 --tag wb$s --seed $s > output/logs/v9_wb${s}_85.log 2>&1; done
.venv/bin/python v9_gbdt.py --obj binary --tag g1 --val 85 > output/logs/v9_g1_85.log 2>&1
.venv/bin/python v9_gbdt.py --obj rank --tag g2 --val 85 > output/logs/v9_g2_85.log 2>&1
touch output/logs/v9_bce.done
