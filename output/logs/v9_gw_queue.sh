#!/bin/sh
# v9: GBDT di kandidat lebar v8w (val + test). Setelah antrean rank-BCE.
cd /root/IR_KaggleComp
until [ -f output/logs/v9_rb.done ]; do sleep 30; done
.venv/bin/python v9_gbdt.py --pfx v8w --obj binary --tag gw1 --val 71,78,85 > output/logs/v9_gw1.log 2>&1
.venv/bin/python v9_gbdt.py --pfx v8w --obj rank --tag gw2 --val 71,78,85 > output/logs/v9_gw2.log 2>&1
touch output/logs/v9_gw.done
