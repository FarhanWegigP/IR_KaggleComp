cd /root/IR_KaggleComp
while [ ! -f output/logs/sc_all.done ]; do sleep 30; done
# fc untuk cut 50/53 tidak ada: fitur fc,g memakai maks 5 cut yang tersedia
while IFS=$'\t' read -r tag depth trees lr mcw pairs col ncut neg feat; do
  .venv/bin/python v9_gbdt.py --algo xgb --obj rank --pfx v8 --depth $depth --trees $trees --lr $lr --mcw $mcw --pairs $pairs --col $col --ncut $ncut --neg $neg --addf $feat --val 67,71,78 --tag $tag > output/logs/rdoe_$tag.log 2>&1
  r=$(grep -o "val 0\.[0-9]*" output/logs/rdoe_$tag.log | cut -c5- | tr '\n' '\t')
  echo -e "$tag\t$depth\t$trees\t$lr\t$mcw\t$pairs\t$col\t$ncut\t$neg\t$feat\t$r" >> output/logs/rdoe_results.tsv
done < output/logs/rdoe_cfg.tsv
touch output/logs/rdoe.done
