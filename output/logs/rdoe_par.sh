cd /root/IR_KaggleComp
ADOPT=953788 bash output/logs/rdoe_worker.sh &
bash output/logs/rdoe_worker.sh &
sleep 20; bash output/logs/rdoe_worker.sh &
wait; touch output/logs/rdoe.done
