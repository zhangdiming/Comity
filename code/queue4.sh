#!/bin/bash
source ~/edgeadart/env.sh
until grep -q QUEUE3DONE queue3.log; do sleep 60; done
for m in yolo11n yolov8n mobilenetv3_small efficientnet_lite0 yolo11n_seg deit_tiny; do
    python scenario.py --model $m --seeds 4,5 --runtimes static,async-nom,async-best,oracle,edgeadart,learned >> results/scenario_$m.log 2>&1
done
echo SEEDS45DONE
python memory.py all > results/memory.log 2>&1
for m in yolo11n mobilenetv3_small; do python thermal.py $m > results/thermal_$m.log 2>&1; done
echo QUEUE4DONE
