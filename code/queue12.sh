#!/bin/bash
cd ~/edgeadart; source ~/edgeadart/env.sh
until grep -q QUEUE11DONE results/queue11.log 2>/dev/null && nvpmodel -q | grep -q "NV Power Mode: 15W"; do sleep 60; done
echo "15W seen $(date '+%F %T')"; sleep 60
md5sum charac_pm.py charac.py charac2.py charac3.py run.py edgert.py cotenant.py > results/md5_queue12.txt
for m in yolo11n mobilenetv3_small efficientnet_lite0 yolov8n yolo11n_seg deit_tiny; do
    python charac_pm.py --model $m --expect 15W > results/charac_pm15W_$m.log 2>&1
done
echo PM15DONE
