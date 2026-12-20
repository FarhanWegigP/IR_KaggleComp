cd /root/IR_KaggleComp
rec(){ r=$(grep -o "val 0\.[0-9]*" output/logs/rdoe_$1.log | cut -c5- | tr '\n' '\t'); echo -e "$(grep "^$1	" output/logs/rdoe_cfg.tsv)\t$r" >> output/logs/rdoe_results.tsv; }
if [ -n "$ADOPT" ]; then while kill -0 $ADOPT 2>/dev/null; do sleep 3; done; rec r02; fi
while IFS=$'\t' read -r tag depth trees lr mcw pairs col ncut neg feat; do
  mkdir output/logs/rclaim/$tag 2>/dev/null || continue
  OMP_NUM_THREADS=4 POLARS_MAX_THREADS=4 .venv/bin/python v9_gbdt.py --algo xgb --obj rank --pfx v8 --depth $depth --trees $trees --lr $lr --mcw $mcw --pairs $pairs --col $col --ncut $ncut --neg $neg --addf $feat --val 67,71,78 --tag $tag > output/logs/rdoe_$tag.log 2>&1 < /dev/null
  rec $tag
done < output/logs/rdoe_cfg.tsv
