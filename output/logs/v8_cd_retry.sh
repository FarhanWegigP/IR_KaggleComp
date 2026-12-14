cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until [ -f output/logs/v8_d2.done ]; do sleep 20; done
.venv/bin/python v8_extra.py 57,60,64,67,71,74,78,85 > output/logs/v8_extra.log 2>&1
run(){ t=$1; shift; .venv/bin/python v8b.py fit --val 71,78 --trials 0 --tag $t "$@" > output/logs/v8_$t.log 2>&1; }
run d1 --model ctx --epochs 20
run c1 --model mlp --epochs 30 --extra
run cd1 --model ctx --epochs 20 --extra
touch output/logs/v8_cd_retry.done
