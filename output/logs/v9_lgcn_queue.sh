#!/bin/sh
# v9 loop: LightGCN 10 epoch untuk semua cut -> fitur lg_* -> MLP c1 + fitur LightGCN
cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True LG_EP=10
V8PFX=v8 .venv/bin/python v9_lgcn.py feats 78,71,57,60,64,67,74,85 > output/logs/v9_lgfeat_v8.log 2>&1
.venv/bin/python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --addf g --val 71,78 --tag lgc > output/logs/v9_lgc.log 2>&1
touch output/logs/v9_lgcn.done
