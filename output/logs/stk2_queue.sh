cd /root/IR_KaggleComp
while [ ! -f output/logs/stk_base.done ]; do sleep 60; done
.venv/bin/python v9_stack2.py sa,sb,sc 71,78 > output/logs/stk2.log 2>&1
touch output/logs/stk2.done
