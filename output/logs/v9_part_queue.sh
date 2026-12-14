cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PARTIAL=1
.venv/bin/python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --addf r --val 71,78 --tag prc > output/logs/v9_prc.log 2>&1
touch output/logs/v9_part.done
