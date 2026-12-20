#!/bin/sh
cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -c "
import v4_ease as E; E.DEV='cpu'
for c in (50, 53): E.fit(c)
" > output/logs/v9_ease_5053.log 2>&1
V8PFX=v8 .venv/bin/python v8_extra.py 50,53 > output/logs/v9_extra_5053.log 2>&1
V8CUTS=50,53,57,60,64,67,71,74,78 .venv/bin/python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --val 71,78 --tag c1m > output/logs/v9_c1m.log 2>&1
touch output/logs/v9_more2.done
