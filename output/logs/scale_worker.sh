# skala besar di sekitar r02: lebih banyak cut / pohon / negatif
cd /root/IR_KaggleComp; mkdir -p output/logs/sclaim
while [ ! -f output/logs/rdoe.done ]; do sleep 15; done
while IFS=$'\t' read -r tag depth trees neg cuts need; do
  mkdir output/logs/sclaim/$tag 2>/dev/null || continue
  [ $need = 1 ] && while [ ! -f output/logs/more_build.done ]; do sleep 15; done
  C="--ncut 99"; [ $cuts != ncut ] && C="$C --cuts $cuts"
  OMP_NUM_THREADS=4 POLARS_MAX_THREADS=4 .venv/bin/python v9_gbdt.py --algo xgb --obj rank --pfx v8 --depth $depth --trees $trees --lr 0.05 --mcw 100 --pairs 60 --col 0.3 $C --neg $neg --addf r,te --val 78,71,67 --tag $tag > output/logs/scale_$tag.log 2>&1 </dev/null
  echo "$tag exit $?" >> output/logs/scale_$tag.log
done < output/logs/scale_cfg.tsv
echo "worker selesai" >> output/logs/scale_done.txt
