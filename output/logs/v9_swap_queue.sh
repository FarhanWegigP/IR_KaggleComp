#!/bin/sh
# v9: matriks penggantian komponen pada c1 (MLP+C, listwise, std, seed 0 = 0.4273/0.4201)
cd /root/IR_KaggleComp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B=".venv/bin/python v8b.py fit --val 71,78 --trials 0 --epochs 30 --extra --model mlp"
.venv/bin/python v9_gbdt.py --obj binary --tag g1 > output/logs/v9_g1.log 2>&1
.venv/bin/python v9_gbdt.py --obj rank --tag g2 > output/logs/v9_g2.log 2>&1
$B --tag x_bce --loss bce > output/logs/v9_x_bce.log 2>&1
$B --tag x_bpr --loss bpr > output/logs/v9_x_bpr.log 2>&1
$B --tag x_lwt --loss listwise_t > output/logs/v9_x_lwt.log 2>&1
.venv/bin/python v8b.py fit --val 71,78 --trials 0 --epochs 30 --extra --model deep --tag x_deep > output/logs/v9_x_deep.log 2>&1
.venv/bin/python v8b.py fit --val 71,78 --trials 0 --epochs 30 --extra --model dcn --tag x_dcn > output/logs/v9_x_dcn.log 2>&1
.venv/bin/python v8b.py fit --val 71,78 --trials 0 --epochs 30 --extra --model set --tag x_set > output/logs/v9_x_set.log 2>&1
$B --tag x_rank --norm rank > output/logs/v9_x_rank.log 2>&1
$B --tag x_nonwb --dropf nwb,has_nwb > output/logs/v9_x_nonwb.log 2>&1
$B --tag x_nosas --dropf sas,has_sas > output/logs/v9_x_nosas.log 2>&1
$B --tag x_noease --dropf ease,has_ease > output/logs/v9_x_noease.log 2>&1
touch output/logs/v9_swap.done
