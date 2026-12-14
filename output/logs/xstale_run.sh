cd /root/IR_KaggleComp
OMP_NUM_THREADS=4 POLARS_MAX_THREADS=4 .venv/bin/python v9_xstale.py check 71 > output/logs/xstale_check.log 2>&1
echo "EXIT $?" >> output/logs/xstale_check.log
