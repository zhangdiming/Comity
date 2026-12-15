#!/bin/bash
cd ~/edgeadart; source ~/edgeadart/env.sh
until grep -q QUEUE8DONE queue8.log; do sleep 30; done
for f in controllers.py scenario_r4.py charac3.py analyze_r4.py scenario_heldout.py; do cp stage9/$f .$f.new && mv .$f.new $f; done
md5sum controllers.py scenario_r4.py charac3.py scenario_heldout.py run.py cotenant.py edgert.py > results/md5_queue9.txt
for m in yolo11n efficientnet_lite0; do
    python scenario_r4.py --model $m --seeds 1 --runtimes edgeadart-typed --tdir traces_r4_smoke13 >> results/smoke13.log 2>&1
done
echo SMOKE13
for m in yolo11n mobilenetv3_small efficientnet_lite0 yolov8n yolo11n_seg deit_tiny; do
    python charac3.py --model $m --gpulat yolo11n_seg_fp16:30 --conditions lat_gpu --labels lat_h1 --loads 0.35,0.6 \
        --out results/charac4_$m.jsonl > results/charac4_$m.log 2>&1
    python charac3.py --model $m --gpulat efficientnet_lite0_fp16:100 --conditions lat_gpu --labels lat_h2 --loads 0.6,0.8 \
        --out results/charac4_$m.jsonl >> results/charac4_$m.log 2>&1
done
echo CHARAC4DONE
until [ -f GO9 ]; do sleep 30; done
for m in $(cat GO9); do
    python scenario_heldout.py --model $m >> results/heldout_$m.log 2>&1
done
echo QUEUE9DONE
