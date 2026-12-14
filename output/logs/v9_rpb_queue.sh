cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RP_BETA=0 RP_SUF=r0 .venv/bin/python v9_rp3.py feats 57,60,64,67,71,74,78,85 > output/logs/v9_rpfeat_r0.log 2>&1
RP_BETA=0.6 RP_SUF=r6 .venv/bin/python v9_rp3.py feats 57,60,64,67,71,74,78,85 > output/logs/v9_rpfeat_r6.log 2>&1
F="fit --trials 0 --epochs 30 --extra --model mlp --val 71,78"
.venv/bin/python v8b.py $F --addf r,r0,r6 --tag rpb3 > output/logs/v9_rpb3.log 2>&1
.venv/bin/python v8b.py $F --addf r6 --tag rp6 > output/logs/v9_rp6.log 2>&1
touch output/logs/v9_rpb.done
