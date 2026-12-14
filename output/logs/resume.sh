#!/bin/bash
# lanjutkan semua antrean; aman dijalankan ulang (yang sudah 'exit 0' dilewati)
cd /root/IR_KaggleComp; export OMP_NUM_THREADS=4 POLARS_MAX_THREADS=4
rm -rf output/logs/runclaim; mkdir -p output/logs/runclaim
bash output/logs/throttle50.sh &
( D=51,52,54,55,56,58,59,61,62,63,65,66,68,69,70,72,73,75,76,77
  for k in 1 2 3; do .venv/bin/python v9_xstale.py $D > output/logs/more_x.log 2>&1 && break; sleep 60; done
  ok=1; for c in ${D//,/ }; do for s in x r te; do [ -f cache/v8${s}_$c.parquet ] || ok=0; done; done
  [ $ok = 1 ] && touch output/logs/more_build.done || echo "Error build tidak lengkap" >> output/logs/more_x.log ) &
BP=$!
{ cat output/logs/seed_cfg.tsv | grep -v "^r02s"
  for s in 1 2 3; do printf "r09s$s\t--lr 0.05 --mcw 100 --pairs 30 --col 0.3 --trees 1000 --depth 6 --ncut 5 --seed $s\n"; done
  R="--lr 0.05 --mcw 100 --pairs 30 --col 0.3 --depth 6 --ncut 99"
  printf "m_s1\t$R --trees 1000 --cuts step1\nm_s2\t$R --trees 1000 --cuts step2\nm_s3\t$R --trees 1000 --cuts step3\nm_s1t3k\t$R --trees 3000 --cuts step1\nm_s2t3k\t$R --trees 3000 --cuts step2\nm_t3k\t$R --trees 3000\n"
  grep "^r02s" output/logs/seed_cfg.tsv; } > output/logs/run_cfg.tsv
w(){ while IFS=$'\t' read -r tag cfg; do
  grep -q "exit 0" output/logs/scale_$tag.log 2>/dev/null && continue
  mkdir output/logs/runclaim/$tag 2>/dev/null || continue
  [[ $cfg == *step* ]] && wait_build
  for k in 1 2 3; do
    .venv/bin/python v9_gbdt.py --algo xgb --obj rank --pfx v8 --neg 0.2 --addf r,te --val 78,71 $cfg --tag $tag > output/logs/scale_$tag.log 2>&1 </dev/null; rc=$?
    echo "$tag exit $rc" >> output/logs/scale_$tag.log; [ $rc = 0 ] && break; sleep 60
  done
done < output/logs/run_cfg.tsv; }
wait_build(){ while kill -0 $BP 2>/dev/null; do sleep 10; done; }
w & A=$!; sleep 3; w & B=$!; sleep 3; w & C=$!
wait $BP $A $B $C; touch output/logs/resume.done output/logs/throttle.off
