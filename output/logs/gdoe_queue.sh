cd /root/IR_KaggleComp
while [ ! -f output/logs/doe_p2.done ]; do sleep 60; done
bash output/logs/gdoe_run.sh
