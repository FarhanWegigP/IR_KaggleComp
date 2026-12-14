#!/bin/sh
cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until [ -f output/logs/v9_rk.done ]; do sleep 30; done
.venv/bin/python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --loss mix --val 71,78 --tag mx0 > output/logs/v9_mx0.log 2>&1
V8PFX=v8w .venv/bin/python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --norm rank --val 71,78 --tag wr0 > output/logs/v9_wr0.log 2>&1
touch output/logs/v9_mix.done
