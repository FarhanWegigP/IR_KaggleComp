#!/bin/sh
cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TL_LAM=30000 V8PFX=v8 .venv/bin/python v9_tlin.py feats 57,60,64,67,71,74,78,85 > output/logs/v9_tlfeat_v8.log 2>&1
.venv/bin/python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --addf t --val 71,78 --tag tlc > output/logs/v9_tlc.log 2>&1
touch output/logs/v9_tlin.done
