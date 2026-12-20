cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True V8CPU=1 V8CUTS=50,53,57,60,64,67,71,74,78
while [ ! -f output/logs/gdoe_78.done ] || pgrep -f gdoe_pass2.sh >/dev/null; do sleep 60; done
# basis 1: MLP listwise (d06-like) ; basis 2: MLP BCE (d10-like) ; basis 3: XGB rank (v8 + r,te)
V8WD=1e-3 .venv/bin/python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --hid 64 --drop 0.1 --lr 0.0015 --decay 0.3 --addf r --val 64,67,74,71,78,85 --tag sa > output/logs/stk_sa.log 2>&1
.venv/bin/python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --hid 256 --drop 0.1 --lr 0.0015 --loss bce --addf r --val 64,67,74,71,78,85 --tag sb > output/logs/stk_sb.log 2>&1
.venv/bin/python v9_gbdt.py --algo xgb --obj rank --depth 6 --neg 0.2 --trees 1000 --pfx v8 --addf r,te --val 64,67,74,71,78,85 --tag sc > output/logs/stk_sc.log 2>&1
touch output/logs/stk_base.done
CFG=cdoe_cfg.tsv bash output/logs/gdoe_run.sh
touch output/logs/cdoe.done
