#!/bin/sh
# v9 loop: NWB seed kedua (h12) -> fitur rata-rata -> MLP c1 (listwise v8) & wb (BCE v8w)
cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until [ -f output/logs/v9_mix.done ]; do sleep 30; done
B='"item_feats":true,"ctx":true,"arch":"hstu","fourier":true,"repeat_head":true,"bs":1024,"lr":0.001,"drop":0.2,"wd":0.05,"tok_drop":0.2,"aux_cap":60,"aux_click":1.0'
for cut in 71 78 57 60 64 67 74 85; do
  [ -f cache/v6_h12_$cut.pt ] || .venv/bin/python v6_nwb2.py --cut $cut --exp h12 --epochs 2 --cfg "{$B,\"aux_next\":1.0,\"xhead\":true,\"seed\":7}" --note "h12 = h11 seed 7" > output/logs/v6_h12_$cut.log 2>&1
done
V8PFX=v8 .venv/bin/python v9_nwb2feat.py 57,60,64,67,71,74,78,85 > output/logs/v9_n2feat_v8.log 2>&1
V8PFX=v8w .venv/bin/python v9_nwb2feat.py 57,60,64,67,71,74,78,85 > output/logs/v9_n2feat_v8w.log 2>&1
.venv/bin/python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --nwb2 --val 71,78 --tag n2c > output/logs/v9_n2c.log 2>&1
V8PFX=v8w .venv/bin/python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --loss bce --nwb2 --val 71,78 --tag n2wb > output/logs/v9_n2wb.log 2>&1
touch output/logs/v9_nwb2.done
