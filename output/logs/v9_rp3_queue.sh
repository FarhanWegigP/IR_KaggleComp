cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True RP_BETA=0.3
.venv/bin/python v9_rp3.py feats 57,60,64,67,71,74,85 > output/logs/v9_rpfeat.log 2>&1
.venv/bin/python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --addf r --val 71,78 --tag rpc > output/logs/v9_rpc.log 2>&1
touch output/logs/v9_rp3.done
