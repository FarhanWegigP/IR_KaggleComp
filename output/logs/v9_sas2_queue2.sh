#!/bin/sh
# v9 loop: n2c seed 1-3, lalu SASRec seed kedua -> fitur -> MLP.
cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until [ -f output/logs/v9_nwb2.done ]; do sleep 30; done
for s in 1 2 3; do .venv/bin/python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --nwb2 --val 71,78 --tag n2cs$s --seed $s > output/logs/v9_n2cs$s.log 2>&1; done
touch output/logs/v9_n2cs.done
SAS_TAG=b SAS_BS=256 SAS_NNEG=2048 .venv/bin/python v3_sas_train_all.py 71 78 57 60 64 67 74 85 > output/logs/v9_sasb_train.log 2>&1
SAS_TAG=b V8PFX=v8 .venv/bin/python v9_sas2feat.py 57,60,64,67,71,74,78,85 > output/logs/v9_s2feat_v8.log 2>&1
SAS_TAG=b V8PFX=v8w .venv/bin/python v9_sas2feat.py 57,60,64,67,71,74,78,85 > output/logs/v9_s2feat_v8w.log 2>&1
.venv/bin/python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --sas2 --val 71,78 --tag s2c > output/logs/v9_s2c.log 2>&1
.venv/bin/python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --sas2 --nwb2 --val 71,78 --tag s2n2c > output/logs/v9_s2n2c.log 2>&1
touch output/logs/v9_sas2.done
