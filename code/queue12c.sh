#!/bin/bash
cd ~/edgeadart; source ~/edgeadart/env.sh
want="cpu_max 1497600 gpu performance 612000000 emc_max 2133000000"
until grep -q QUEUE11DONE results/queue11b.log 2>/dev/null && [ "$(bash clocks.sh)" = "$want" ]; do sleep 60; done
echo "15W limits seen $(date '+%F %T %Z')"; sleep 60
md5sum charac_pm.py charac.py charac2.py charac3.py run.py edgert.py cotenant.py clocks.sh > results/md5_queue12c.txt
for m in yolo11n mobilenetv3_small efficientnet_lite0 yolov8n yolo11n_seg deit_tiny; do
    python charac_pm.py --model $m --expect 15W > results/charac_pm15W_$m.log 2>&1
done
bash clocks.sh
echo PM15DONE
