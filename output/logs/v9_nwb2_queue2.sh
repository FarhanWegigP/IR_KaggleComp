#!/bin/sh
# v9 loop: NWB h12 dengan retry OOM (bs 1024 -> 768), lalu fitur + MLP.
cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f "v6_nwb2.py --cut 57 --exp h12" >/dev/null; do sleep 30; done
B='"item_feats":true,"ctx":true,"arch":"hstu","fourier":true,"repeat_head":true,"lr":0.001,"drop":0.2,"wd":0.05,"tok_drop":0.2,"aux_cap":60,"aux_click":1.0'
for cut in 57 60 64 67 74 78 85; do
  for bs in 1024 1024 768 768; do
    [ -f cache/v6_h12_$cut.pt ] && break
    .venv/bin/python v6_nwb2.py --cut $cut --exp h12 --epochs 2 --cfg "{$B,\"bs\":$bs,\"aux_next\":1.0,\"xhead\":true,\"seed\":7}" --note "h12 = h11 seed 7 bs $bs" > output/logs/v6_h12_$cut.log 2>&1
  done
done
for cut in 57 60 64 67 71 74 78 85; do [ -f cache/v6_h12_$cut.pt ] || { echo "GAGAL h12 $cut" > output/logs/v9_nwb2_FAIL.log; exit 1; }; done
V8PFX=v8 .venv/bin/python v9_nwb2feat.py 57,60,64,67,71,74,78,85 > output/logs/v9_n2feat_v8.log 2>&1
V8PFX=v8w .venv/bin/python v9_nwb2feat.py 57,60,64,67,71,74,78,85 > output/logs/v9_n2feat_v8w.log 2>&1
.venv/bin/python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --nwb2 --val 71,78 --tag n2c > output/logs/v9_n2c.log 2>&1
V8PFX=v8w .venv/bin/python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --loss bce --nwb2 --val 71,78 --tag n2wb > output/logs/v9_n2wb.log 2>&1
touch output/logs/v9_nwb2.done
