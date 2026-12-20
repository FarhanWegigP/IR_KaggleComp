cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f "[v]6_nwb2.py --cut 85 --exp g11" >/dev/null; do sleep 15; done
B='"item_feats":true,"ctx":true,"arch":"hstu","fourier":true,"repeat_head":true,"bs":1024,"lr":0.001,"drop":0.2,"wd":0.05,"tok_drop":0.2,"aux_cap":60,"aux_click":1.0'
.venv/bin/python v4_exp.py --exp h0 --blocks ease --models xgbbin,xgb --drop cat_id,cat1_id,brand_id --note "E3 tanpa ID kategori/brand mentah (bug Categorical)" > output/logs/h0.log 2>&1
for cut in 78 71 85 57 60 64 67 74; do
  [ -f cache/v6_h11_$cut.pt ] || .venv/bin/python v6_nwb2.py --cut $cut --exp h11 --epochs 2 --cfg "{$B,\"aux_next\":1.0,\"xhead\":true}" --note "h11 (g11, ID deterministik)" > output/logs/v6_h11_$cut.log 2>&1
done
.venv/bin/python v4_exp.py --exp h1 --blocks ease,nwb --models xgbbin,xgb --sub --note "E3 + fitur NWB-2 (h11)" > output/logs/h1.log 2>&1
.venv/bin/python v4_exp.py --exp h1d --blocks ease,nwb --models xgbbin,xgb --sub --drop cat_id,cat1_id,brand_id --note "h1 tanpa ID mentah" > output/logs/h1d.log 2>&1
echo HYBRIDDONE > output/logs/hybrid.done
for cut in 85 71; do
  .venv/bin/python v6_nwb2.py --cut $cut --exp g12 --epochs 2 --cfg "{$B,\"aux_next\":1.0,\"xhead\":true,\"xk\":300}" --note "F4 g12" > output/logs/v6_g12_$cut.log 2>&1
  .venv/bin/python v6_nwb2.py --cut $cut --exp g5 --epochs 4 --cfg "{$B,\"aux_next\":2.5,\"next_max\":16384,\"next_neg\":8192}" --note "F4 g5" > output/logs/v6_g5_$cut.log 2>&1
  .venv/bin/python v6_nwb2.py --cut $cut --exp g4a --epochs 1 --cfg "{$B,\"aux_next\":1.5}" --note "F4 g4a" > output/logs/v6_g4a_$cut.log 2>&1
done
.venv/bin/python v6_ens.py --cut 85 --out v6_ens_h11_g12_g5_g4a h11 g12 g5 g4a > output/logs/v6_ens_85.log 2>&1
.venv/bin/python v6_ens.py --cut 71 h11 g12 g5 g4a > output/logs/v6_ens_71.log 2>&1
echo ALLDONE > output/logs/queue3.done
