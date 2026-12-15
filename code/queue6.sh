#!/bin/bash
source ~/edgeadart/env.sh
for m in yolo11n mobilenetv3_small efficientnet_lite0 yolov8n yolo11n_seg deit_tiny; do
    python charac2.py --model $m > results/charac2_$m.log 2>&1
done
echo CHARAC2DONE
for m in yolo11n yolov8n mobilenetv3_small efficientnet_lite0 yolo11n_seg deit_tiny; do
    python breakdown.py $m > results/breakdown_$m.log 2>&1
    python audit.py $m 200 > results/audit_$m.log 2>&1
done
echo PREP6DONE
until [ -f GO6 ]; do sleep 20; done
bash ./queue7.sh
echo QUEUE6DONE
