cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python v9_fc.py feats 57,60,64,67,71,74,78,85 > output/logs/v9_fcfeat.log 2>&1
.venv/bin/python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --addf r,fc --val 71,78 --tag fcc > output/logs/v9_fcc.log 2>&1
touch output/logs/v9_fc.done
