cd /root/IR_KaggleComp
until [ -f output/logs/v8_f2.done ]; do sleep 30; done
.venv/bin/python v8_simple.py fit --val 85 --trials 0 --model mlp --tag m2 --epochs 30 > output/logs/v8_m2_85.log 2>&1
.venv/bin/python v8_simple.py fit --val 85 --trials 0 --model mlp --tag m3 --epochs 15 --decay 0.5 > output/logs/v8_m3_85.log 2>&1
.venv/bin/python v8_simple.py fit --val 85 --trials 0 --model mlp --tag m4 --epochs 15 --hid 128 > output/logs/v8_m4_85.log 2>&1
.venv/bin/python v8_simple.py fit --val 85 --trials 0 --model mlp --tag m5 --epochs 15 --drop 0.3 > output/logs/v8_m5_85.log 2>&1
.venv/bin/python v8_simple.py fit --val 85 --trials 0 --model mlp --tag m6 --epochs 15 --hid 128 --decay 0.5 --drop 0.2 > output/logs/v8_m6_85.log 2>&1
touch output/logs/v8_test.done
