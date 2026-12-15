#!/bin/bash
source ~/edgeadart/env.sh
until grep -q CHARACDONE charac.log; do sleep 30; done
cp edgert.py.next edgert.py; cp run.py.next run.py; cp charac.py.next charac.py
python export_unseen.py && python -W ignore build_engines.py yolo11n_seg deit_tiny 2>&1 | grep -vE "\[W\]|warn"
python smoke_ctl.py > smoke_ctl.log 2>&1
for m in mobilenetv3_small efficientnet_lite0; do python charac.py --model $m --rates 500,800,1200 --workers 1,3,5; done
python charac.py --model yolo11n_seg --workers 1,3,5
python charac.py --model deit_tiny --rates 150,300,500,800 --workers 1,3,5
echo QUEUE2DONE
