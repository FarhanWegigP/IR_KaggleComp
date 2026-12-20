cd /root/IR_KaggleComp
until [ -f output/logs/v8_cd.done ]; do sleep 20; done
.venv/bin/python v8b.py fit --val 71,78 --trials 0 --tag d2 --model ctx --epochs 6 --daily > output/logs/v8_d2.log 2>&1
touch output/logs/v8_d2.done
