cd /root/IR_KaggleComp
while [ "$(wc -l < output/logs/scale_done.txt 2>/dev/null || echo 0)" -lt 2 ]; do sleep 30; done
for o in yeti qsm; do timeout 3600 .venv/bin/python v9_gbdt.py --algo cat --obj $o --depth 6 --neg 0.2 --trees 1000 --pfx v8 --addf r,te --val 78,71 --tag c2$o > output/logs/cat2_$o.log 2>&1; done
touch output/logs/cat2.done
