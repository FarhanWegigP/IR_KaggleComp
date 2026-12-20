cd /root/IR_KaggleComp
G="--algo xgb --obj rank --depth 6 --neg 0.2 --trees 1000 --pfx v8 --addf r,te"
for s in 1 2 3; do .venv/bin/python v9_gbdt.py $G --seed $s --val 71,78,85 --tag scs$s > output/logs/v9_scs$s.log 2>&1; done
touch output/logs/sc_seeds.done
.venv/bin/python v9_gbdt.py --algo cat --obj binary --depth 6 --neg 0.4 --trees 3000 --pfx v8w --addf r,te,fc --val 71 --tag k04 > output/logs/v9_k04_71.log 2>&1
CFG=cdoe_cfg.tsv bash output/logs/gdoe_run.sh
touch output/logs/sc_all.done
