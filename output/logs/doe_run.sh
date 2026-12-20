cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True V8CPU=1
VAL=${VAL:-78}
while IFS=$'\t' read -r tag hid drop lr ep loss decay feat wd; do
  [ -f output/logs/doe_${tag}_${VAL}.log ] && grep -q "val 0" output/logs/doe_${tag}_${VAL}.log && continue
  AF=""; [ "$feat" != "-" ] && AF="--addf $feat"
  V8WD=$wd .venv/bin/python v8b.py fit --trials 0 --epochs $ep --extra --model mlp --hid $hid --drop $drop --lr $lr --loss $loss --decay $decay $AF --val $VAL --tag $tag > output/logs/doe_${tag}_${VAL}.log 2>&1
  r=$(grep -o "val 0\.[0-9]*" output/logs/doe_${tag}_${VAL}.log | tail -1)
  echo -e "$tag\t$hid\t$drop\t$lr\t$ep\t$loss\t$decay\t$feat\t$wd\t$VAL\t$r" >> output/logs/doe_results.tsv
done < output/logs/${CFG:-doe_cfg.tsv}
touch output/logs/doe_${VAL}.done
