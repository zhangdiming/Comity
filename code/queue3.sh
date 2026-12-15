#!/bin/bash
source ~/edgeadart/env.sh
until grep -q QUEUE2DONE queue2.log; do sleep 30; done
pip install -q scikit-learn
python learned.py train results/charac_{mobilenetv3_small,efficientnet_lite0,yolov8n,yolo11n}.jsonl \
    --unseen results/charac_{yolo11n_seg,deit_tiny}.jsonl > results/learned_train.log 2>&1
for m in yolo11n yolov8n mobilenetv3_small efficientnet_lite0 yolo11n_seg deit_tiny; do
    python breakdown.py $m > results/breakdown_$m.log 2>&1
    python audit.py $m 200 > results/audit_$m.log 2>&1
done
python smoke_ctl.py > smoke_ctl2.log 2>&1
python smoke_ctl.py learned > smoke_learned.log 2>&1
echo PREPDONE
until [ -f GO ]; do sleep 20; done
for m in $(cat GO); do
    python scenario.py --model $m --runtimes static,async-nom,async-best,oracle,edgeadart,learned >> results/scenario_$m.log 2>&1
done
echo QUEUE3DONE
