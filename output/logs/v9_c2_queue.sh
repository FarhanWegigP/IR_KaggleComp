#!/bin/sh
cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for s in 1 2 3; do .venv/bin/python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --sasrep sb --nwb2 --addf t --val 71,78 --tag c2s$s --seed $s > output/logs/v9_c2s$s.log 2>&1; done
touch output/logs/v9_c2.done
