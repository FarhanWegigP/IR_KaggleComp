cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True V8BS=640
while [ ! -f output/logs/v9_allr.done ]; do sleep 60; done
for s in 0 1 2 3; do V8PFX=v8w .venv/bin/python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --addf r --loss bce --val 85 --tag wbr$s --seed $s > output/logs/v9_wbr${s}_85.log 2>&1; done
touch output/logs/v9_wbr85.done
