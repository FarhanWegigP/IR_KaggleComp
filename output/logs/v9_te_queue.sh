cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while [ ! -f output/logs/v9_lgcn.done ]; do sleep 60; done
.venv/bin/python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --addf te --val 71,78 --tag tec > output/logs/v9_tec.log 2>&1
touch output/logs/v9_te.done
