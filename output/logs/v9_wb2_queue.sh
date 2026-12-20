#!/bin/sh
cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True SAS_TAG=big SAS_D=256 SAS_LEN=128 SAS_EP=8 SAS_BS=512 SAS_NNEG=4096
S2SUF=sb V8PFX=v8w .venv/bin/python v9_sas2feat.py 57,60,64,67,71,74,78,85 > output/logs/v9_sbfeat_v8w.log 2>&1
TL_LAM=30000 V8PFX=v8w .venv/bin/python v9_tlin.py feats 57,60,64,67,71,74,78,85 > output/logs/v9_tlfeat_v8w.log 2>&1
for s in 0 1; do V8PFX=v8w .venv/bin/python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --loss bce --sasrep sb --nwb2 --addf t --val 71,78 --tag wb2s$s --seed $s > output/logs/v9_wb2s$s.log 2>&1; done
touch output/logs/v9_wb2.done
