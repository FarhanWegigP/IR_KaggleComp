#!/bin/sh
# v9 loop: tambah cut latih 50 & 53 untuk MLP c1 (SAS + NWB h11 + fitur C), lalu c1 dengan 7 cut.
cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SAS_BS=256 SAS_NNEG=2048 .venv/bin/python v3_sas_train_all.py 50 53 > output/logs/v9_sas_5053.log 2>&1
B='"item_feats":true,"ctx":true,"arch":"hstu","fourier":true,"repeat_head":true,"lr":0.001,"drop":0.2,"wd":0.05,"tok_drop":0.2,"aux_cap":60,"aux_click":1.0'
for cut in 50 53; do
  for bs in 1024 1024 768; do
    [ -f cache/v6_h11_$cut.pt ] && break
    .venv/bin/python v6_nwb2.py --cut $cut --exp h11 --epochs 2 --cfg "{$B,\"bs\":$bs,\"aux_next\":1.0,\"xhead\":true}" --note "h11 cut tambahan" > output/logs/v6_h11_$cut.log 2>&1
  done
done
V8PFX=v8 .venv/bin/python v8_extra.py 50,53 > output/logs/v9_extra_5053.log 2>&1
V8CUTS=50,53,57,60,64,67,71,74,78 .venv/bin/python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --val 71,78 --tag c1m > output/logs/v9_c1m.log 2>&1
touch output/logs/v9_more.done
