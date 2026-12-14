cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True V8PFX=v8w
for s in 1 2 3; do .venv/bin/python v8b.py fit --val 71,78 --trials 0 --tag w1s$s --model mlp --extra --epochs 30 --seed $s > output/logs/v8_w1s$s.log 2>&1; done
for s in 0 1 2 3; do t=w1; [ $s -gt 0 ] && t=w1s$s; .venv/bin/python v8b.py fit --val 85 --trials 0 --tag $t --model mlp --extra --epochs 30 --seed $s > output/logs/v8_${t}_85.log 2>&1; done
touch output/logs/v8_w2.done
