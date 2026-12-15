#!/bin/bash
cd ~/edgeadart; source ~/edgeadart/env.sh
md5sum controllers.py cotenant.py charac3.py run.py edgert.py scenario.py scenario_r4.py scenario_heavy.py > results/md5_queue10.txt
for m in yolo11n mobilenetv3_small efficientnet_lite0 yolov8n yolo11n_seg deit_tiny; do
    python charac3.py --model $m --gpulat yolo11s_fp16:40 --conditions lat_gpu --labels lat_h3 --loads 0.35,0.6 \
        --out results/charac5_$m.jsonl > results/charac5_$m.log 2>&1
    python charac3.py --model $m --gpulat yolo11s_fp16:60 --conditions lat_gpu --labels lat_h4 --loads 0.35,0.6 \
        --out results/charac5_$m.jsonl >> results/charac5_$m.log 2>&1
done
echo CHARAC5DONE
python scenario_heavy.py --model yolo11n --seeds 99 --runtimes edgeadart-typed,known-kind --tdir traces_heavy_smoke \
    > results/smoke15.log 2>&1
echo SMOKE15
until [ -f GO10 ]; do sleep 30; done
for m in $(cat GO10); do
    python scenario_heavy.py --model $m >> results/heavy_$m.log 2>&1
done
echo QUEUE10DONE
