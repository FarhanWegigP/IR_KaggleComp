#!/bin/sh
cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --cartw 0.3 --val 71,78 --tag ct3 > output/logs/v9_ct3.log 2>&1
.venv/bin/python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --cartw 0.1 --val 71,78 --tag ct1 > output/logs/v9_ct1.log 2>&1
touch output/logs/v9_cart.done
