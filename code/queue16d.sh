#!/bin/bash
cd ~/edgeadart; source ~/edgeadart/env.sh
want="cpu_max 1728000 gpu performance 1020000000 emc_max 3199000000"
[ "$(bash clocks.sh)" = "$want" ] || { echo "clocks not MAXN: $(bash clocks.sh)"; exit 1; }
echo "MAXN clocks seen $(date '+%F %T %Z')"
md5sum yieldrt.py cotenant_y.py cotenant_lead.py controllers_yield3.py scenario_yield.py scenario_yield3.py scenario_lead.py \
    analyze_yield3.py analyze_lead.py controllers.py run.py edgert.py cotenant.py telemetry.py queue16d.sh > results/md5_queue16d.txt
for m in yolo11n mobilenetv3_small yolov8n efficientnet_lite0; do
    echo "Y4dev $m $(date '+%T')"
    python scenario_lead.py --model $m --dev --seeds 93 --tdir traces_lead_dev > results/lead_dev_$m.log 2>&1
done
bash clocks.sh
echo Q16DDONE
