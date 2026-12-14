cd /root/IR_KaggleComp
.venv/bin/python v8_simple.py build $(seq -s, 48 78),85 > output/logs/v8_build_all.log 2>&1
run(){ t=$1; shift; .venv/bin/python v8_simple.py fit --val 71,78 --trials 0 --model mlp --tag $t "$@" > output/logs/v8_$t.log 2>&1; }
run a0 --epochs 30
run a1 --epochs 30 --daywt 1.0 --decay 0.5
run a2 --epochs 30 --daywt 1.0
run b1 --epochs 6 --daily
run b2 --epochs 6 --daily --daywt 1.0 --decay 0.5
touch output/logs/v8_ab.done
