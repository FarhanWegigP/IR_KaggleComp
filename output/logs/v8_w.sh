cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True V8PFX=v8w
.venv/bin/python v8b.py build 57,60,64,67,71,74,85 > output/logs/v8w_build.log 2>&1
.venv/bin/python v8_extra.py 57,60,64,67,71,74,78,85 > output/logs/v8w_extra.log 2>&1
run(){ t=$1; shift; .venv/bin/python v8b.py fit --val 71,78 --trials 0 --tag $t --model mlp --extra "$@" > output/logs/v8_$t.log 2>&1; }
run w1 --epochs 30
run w2 --epochs 30 --hid 128
run w3 --epochs 30 --hid 256 --drop 0.2
touch output/logs/v8_w.done
