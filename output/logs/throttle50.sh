#!/bin/bash
# Jeda-jalan 1 dtk : 1 dtk HANYA utk proses v9_*/v8b.py milik proyek ini (cwd /root/IR_KaggleComp). Stop: touch output/logs/throttle.off
mine(){ for p in $(pgrep -f 'python (v9_|v8b)'); do [ "$(readlink /proc/$p/cwd)" = /root/IR_KaggleComp ] && [[ "$(readlink /proc/$p/exe)" == *python* ]] && echo $p; done; }
trap 'kill -CONT $(mine) 2>/dev/null; exit' EXIT INT TERM
rm -f /root/IR_KaggleComp/output/logs/throttle.off
while [ ! -f /root/IR_KaggleComp/output/logs/throttle.off ]; do
  P=$(mine); [ -n "$P" ] && { renice -n 0 -p $P >/dev/null 2>&1; kill -STOP $P 2>/dev/null; }; sleep 1.2
  [ -n "$P" ] && kill -CONT $P 2>/dev/null; sleep 0.8
done
