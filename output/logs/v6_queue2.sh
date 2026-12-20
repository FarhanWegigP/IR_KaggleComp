cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f "[v]6_nwb2.py --cut 85 --exp g11" >/dev/null; do sleep 15; done
B='"item_feats":true,"ctx":true,"arch":"hstu","fourier":true,"repeat_head":true,"bs":1024,"lr":0.001,"drop":0.2,"wd":0.05,"tok_drop":0.2,"aux_cap":60,"aux_click":1.0'
# --- opsi 2: model g11 di semua cut yang dibutuhkan ranker
for cut in 57 60 64 67 74 71; do
  [ -f cache/v6_g11_$cut.pt ] || .venv/bin/python v6_nwb2.py --cut $cut --exp g11 --epochs 2 --cfg "{$B,\"aux_next\":1.0,\"xhead\":true}" --note "hybrid g11" > output/logs/v6_g11_$cut.log 2>&1
done
.venv/bin/python v4_exp.py --exp h1 --blocks ease,nwb --models xgbbin,xgb --sub --note "E3 + fitur NWB-2 (g11)" > output/logs/h1.log 2>&1
echo H1DONE >> output/logs/h1.log
# --- opsi 1: sisa ensemble model baru
for cut in 85 71; do
  .venv/bin/python v6_nwb2.py --cut $cut --exp g12 --epochs 2 --cfg "{$B,\"aux_next\":1.0,\"xhead\":true,\"xk\":300}" --note "F4 g12" > output/logs/v6_g12_$cut.log 2>&1
  .venv/bin/python v6_nwb2.py --cut $cut --exp g5 --epochs 4 --cfg "{$B,\"aux_next\":2.5,\"next_max\":16384,\"next_neg\":8192}" --note "F4 g5" > output/logs/v6_g5_$cut.log 2>&1
  .venv/bin/python v6_nwb2.py --cut $cut --exp g4a --epochs 1 --cfg "{$B,\"aux_next\":1.5}" --note "F4 g4a" > output/logs/v6_g4a_$cut.log 2>&1
done
.venv/bin/python v6_ens.py --cut 85 --out v6_ens_g11_g12_g5_g4a g11 g12 g5 g4a > output/logs/v6_ens_85.log 2>&1
.venv/bin/python v6_ens.py --cut 71 g11 g12 g5 g4a > output/logs/v6_ens_71.log 2>&1
echo ALLDONE >> output/logs/v6_ens_71.log
