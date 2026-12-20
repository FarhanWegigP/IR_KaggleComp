cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True RP_BETA=0.3
.venv/bin/python v9_rp3.py feats 48,50,53 > output/logs/v9_rpfeat_old.log 2>&1
while [ ! -f output/logs/v9_rpens.done ]; do sleep 60; done
.venv/bin/python v9_gbdt.py --obj binary --tag g1r --addf r --val 71,78,85 > output/logs/v9_g1r.log 2>&1
.venv/bin/python v9_gbdt.py --obj rank --tag g2r --addf r --val 71,78,85 > output/logs/v9_g2r.log 2>&1
.venv/bin/python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --norm rank --addf r --val 71,78 --tag xrr > output/logs/v9_xrr.log 2>&1
.venv/bin/python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --norm rank --addf r --val 85 --tag xrr > output/logs/v9_xrr_85.log 2>&1
touch output/logs/v9_allr.done
