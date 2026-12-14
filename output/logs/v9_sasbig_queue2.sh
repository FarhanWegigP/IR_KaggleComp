#!/bin/sh
cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True SAS_TAG=big SAS_D=256 SAS_LEN=128 SAS_EP=8 SAS_BS=512 SAS_NNEG=4096
S2SUF=sb V8PFX=v8 .venv/bin/python v9_sas2feat.py 57,60,64,67,71,74,78,85 > output/logs/v9_sbfeat_v8.log 2>&1
.venv/bin/python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --sasrep sb --val 71,78 --tag sbc > output/logs/v9_sbc.log 2>&1
touch output/logs/v9_sasbig2.done
