cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while kill -0 474676 2>/dev/null; do sleep 15; done
run(){ t=$1; shift; .venv/bin/python v8b.py fit --val 71,78 --trials 0 --tag $t "$@" > output/logs/v8_$t.log 2>&1; }
run d1a --model ctx --epochs 3
run d1b --model ctx --epochs 6 --iddrop 1.0
run c1 --model mlp --epochs 30 --extra
run cd1 --model ctx --epochs 6 --iddrop 1.0 --extra
touch output/logs/v8_cd2.done
