cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
F="fit --trials 0 --epochs 30 --extra --model mlp --addf r --val 71,78"
.venv/bin/python v8b.py $F --daywt 3 --tag dwe > output/logs/v9_dwe.log 2>&1
.venv/bin/python v8b.py $F --daywt -2 --tag dwl > output/logs/v9_dwl.log 2>&1
touch output/logs/v9_dw.done
