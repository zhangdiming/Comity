#!/bin/bash
source ~/edgeadart/env.sh
for m in mobilenetv3_small yolo11n yolov8n efficientnet_lite0 yolo11n_seg deit_tiny; do
    python breakdown.py $m > results/breakdown_$m.log 2>&1
done
echo BREAKDOWN7DONE
for m in yolo11n efficientnet_lite0 mobilenetv3_small; do
    python charac3.py --model $m > results/charac3_$m.log 2>&1
done
echo CHARAC3DONE
python scenario_r4.py --model yolo11n --seeds 1 --runtimes edgeadart,edgeadart-greedy,oracle-polite,gradient2 \
    --tdir traces_r4_smoke > results/smoke7.log 2>&1
echo SMOKE7
until [ -f GO7 ]; do sleep 20; done
for m in $(cat GO7); do
    python scenario_r4.py --model $m >> results/scenario_r4_$m.log 2>&1
done
echo R4DONE
python memory.py all > results/memory.log 2>&1
for m in yolo11n mobilenetv3_small; do python thermal.py $m > results/thermal_$m.log 2>&1; done
echo QUEUE7DONE
