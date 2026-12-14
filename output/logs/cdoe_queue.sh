cd /root/IR_KaggleComp
while [ ! -f output/logs/gdoe_78.done ] || pgrep -f gdoe_pass2.sh >/dev/null; do sleep 60; done
CFG=cdoe_cfg.tsv bash output/logs/gdoe_run.sh
touch output/logs/cdoe.done
