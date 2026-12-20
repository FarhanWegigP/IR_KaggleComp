cd /root/IR_KaggleComp
VAL=${VAL:-78}
while IFS=$'\t' read -r tag algo obj depth neg feat pfx trees; do
  [ -f output/logs/gdoe_${tag}_${VAL}.log ] && grep -q "val 0" output/logs/gdoe_${tag}_${VAL}.log && continue
  AF=""; [ "$feat" != "-" ] && AF="--addf $feat"
  .venv/bin/python v9_gbdt.py --algo $algo --obj $obj --depth $depth --neg $neg --pfx $pfx --trees $trees $AF --val $VAL --tag $tag > output/logs/gdoe_${tag}_${VAL}.log 2>&1
  r=$(grep -o "val 0\.[0-9]*" output/logs/gdoe_${tag}_${VAL}.log | tail -1)
  echo -e "$tag\t$algo\t$obj\t$depth\t$neg\t$feat\t$pfx\t$trees\t$VAL\t$r" >> output/logs/gdoe_results.tsv
done < output/logs/${CFG:-gdoe_cfg.tsv}
touch output/logs/gdoe_${VAL}.done
