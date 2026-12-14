cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for s in 1 2 3; do .venv/bin/python v8b.py fit --val 71,78 --trials 0 --tag c1s$s --model mlp --epochs 30 --extra --seed $s > output/logs/v8_c1s$s.log 2>&1; done
for s in 0 1 2 3; do t=c1; [ $s -gt 0 ] && t=c1s$s; .venv/bin/python v8b.py fit --val 85 --trials 0 --tag $t --model mlp --epochs 30 --extra --seed $s > output/logs/v8_${t}_85.log 2>&1; done
touch output/logs/v8_e.done
