cd /root/IR_KaggleComp
while [ ! -f output/logs/gdoe_78.done ]; do sleep 60; done
rm -f output/logs/gdoe_78.done
bash output/logs/gdoe_run.sh
