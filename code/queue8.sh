#!/bin/bash
source ~/edgeadart/env.sh
until grep -q SMOKE7 queue6.log; do sleep 20; done
kill $(pgrep -f "^(/bin/)?bash \./queue[67]\.sh") 2>/dev/null
for m in yolov8n yolo11n_seg deit_tiny; do
    python charac3.py --model $m > results/charac3_$m.log 2>&1
done
python breakdown.py deit_tiny > results/breakdown_deit_tiny.log 2>&1
echo CHARAC3BDONE
python scenario_r4.py --model efficientnet_lite0 --seeds 1 --runtimes edgeadart,edgeadart-greedy,oracle-polite,gradient2 \
    --tdir traces_r4_smoke8 > results/smoke8.log 2>&1
echo SMOKE8
until [ -f GO8 ]; do sleep 20; done
for m in $(cat GO8); do
    python scenario_r4.py --model $m >> results/scenario_r4_$m.log 2>&1
done
echo R4DONE
python memory.py all > results/memory.log 2>&1
for m in yolo11n mobilenetv3_small; do python thermal.py $m > results/thermal_$m.log 2>&1; done
echo QUEUE8DONE
