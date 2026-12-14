cd /root/IR_KaggleComp
for spec in "lc1:71" "lc2:67,71" "lc3:64,67,71" "lc5:57,60,64,67,71"; do
  n=${spec%%:*}; c=${spec#*:}
  .venv/bin/python v4_exp.py --exp v7$n --blocks ease --drop cat_id,cat1_id,brand_id --models xgbbin --cuts 78 --train78 $c --note "kurva belajar" > output/logs/v7$n.log 2>&1
done
touch output/logs/v7_lc.done
