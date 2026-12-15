#!/bin/bash
cd ~/edgeadart; source ~/edgeadart/env.sh
want="cpu_max 1728000 gpu performance 1020000000 emc_max 3199000000"
[ "$(bash clocks.sh)" = "$want" ] || { echo "clocks not MAXN: $(bash clocks.sh)"; exit 1; }
echo "MAXN clocks seen $(date '+%F %T %Z')"
md5sum yieldrt.py controllers_yield.py controllers_yield3.py scenario_yield.py scenario_yield3.py analyze_yield3.py \
    cotenant_y.py yield_cells.py run.py edgert.py controllers.py cotenant.py queue14d.sh > results/md5_queue14d.txt
for m in yolo11n mobilenetv3_small yolov8n efficientnet_lite0; do
    echo "Y3dev $m $(date '+%T')"
    python scenario_yield3.py --model $m --dev --seeds 91 --tdir traces_y3dev > results/y3dev_$m.log 2>&1
done
bash clocks.sh
echo Q14DDONE
