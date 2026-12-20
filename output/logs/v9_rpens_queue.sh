cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True RP_BETA=0.3
F="fit --trials 0 --epochs 30 --extra --model mlp --addf r"
for s in 1 2 3; do .venv/bin/python v8b.py $F --val 71,78 --tag rpcs$s --seed $s > output/logs/v9_rpcs$s.log 2>&1; done
touch output/logs/v9_rpc_val.done
V8PFX=v8w .venv/bin/python v9_rp3.py feats 57,60,64,67,71,74,78,85 > output/logs/v9_rpfeat_v8w.log 2>&1
for s in 0 1 2 3; do V8PFX=v8w .venv/bin/python v8b.py $F --loss bce --val 71,78 --tag wbr$s --seed $s > output/logs/v9_wbr$s.log 2>&1; done
touch output/logs/v9_wbr_val.done
.venv/bin/python v8b.py $F --val 85 --tag rpc > output/logs/v9_rpc85.log 2>&1
for s in 1 2 3; do .venv/bin/python v8b.py $F --val 85 --tag rpcs$s --seed $s > output/logs/v9_rpcs${s}_85.log 2>&1; done
for s in 0 1 2 3; do V8PFX=v8w .venv/bin/python v8b.py $F --loss bce --val 85 --tag wbr$s --seed $s > output/logs/v9_wbr${s}_85.log 2>&1; done
touch output/logs/v9_rpens.done
