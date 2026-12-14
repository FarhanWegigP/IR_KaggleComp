cd /root/IR_KaggleComp
run(){ t=$1; shift; .venv/bin/python v8_simple.py fit --val 71,78 --trials 0 --model mlp --tag $t "$@" > output/logs/v8_$t.log 2>&1; }
run m2 --epochs 30
run m3 --epochs 15 --decay 0.5
run m4 --epochs 15 --hid 128
run m5 --epochs 15 --drop 0.3
run m6 --epochs 15 --hid 128 --decay 0.5 --drop 0.2
touch output/logs/v8_sweep.done
