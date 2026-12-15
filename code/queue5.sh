#!/bin/bash
source ~/edgeadart/env.sh
until grep -q SEEDS45DONE queue4.log; do sleep 15; done
pkill -f "queue[4].sh"; pkill -f "memory.p[y]"; sleep 3; rm -f results/memory.jsonl
for m in efficientnet_lite0 yolo11n mobilenetv3_small yolov8n deit_tiny yolo11n_seg; do
    python scenario.py --model $m --seeds 1,2,3,4,5 --runtimes edgeadart2 >> results/scenario2_$m.log 2>&1
done
echo SLOTDONE
for m in yolo11n yolov8n mobilenetv3_small efficientnet_lite0 yolo11n_seg deit_tiny; do
    python breakdown.py $m > results/breakdown_$m.log 2>&1
done
echo BREAKDOWNDONE
for m in yolo11n yolov8n mobilenetv3_small efficientnet_lite0 yolo11n_seg deit_tiny; do
    python audit.py $m 200 > results/audit_$m.log 2>&1
done
python memory.py all > results/memory.log 2>&1
for m in yolo11n mobilenetv3_small; do python thermal.py $m > results/thermal_$m.log 2>&1; done
echo QUEUE5DONE
