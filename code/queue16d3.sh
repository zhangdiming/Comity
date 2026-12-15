#!/bin/bash
cd ~/edgeadart; source ~/edgeadart/env.sh
want="cpu_max 1728000 gpu performance 1020000000 emc_max 3199000000"
[ "$(bash clocks.sh)" = "$want" ] || { echo "clocks not MAXN: $(bash clocks.sh)"; exit 1; }
echo "MAXN clocks seen $(date '+%F %T %Z')"
md5sum yieldrt.py cotenant_y.py cotenant_lead.py controllers_yield3.py scenario_yield.py scenario_yield3.py scenario_lead.py \
    analyze_yield3.py analyze_lead.py controllers.py run.py edgert.py cotenant.py telemetry.py queue16d3.sh > results/md5_queue16d3.txt
leftovers() { ps -eo pid=,args= | awk '$2 ~ /python/ && $3 ~ /^cotenant(_y|_lead)?\.py$/ {print $1}'; }
[ -z "$(leftovers)" ] || { echo "co-tenants running before the start: $(leftovers)"; exit 1; }
for m in yolov8n efficientnet_lite0; do
    echo "Y4dev $m $(date '+%T')"
    python scenario_lead.py --model $m --dev --seeds 93 --tdir traces_lead_dev > results/lead_dev_$m.log 2>&1
done
echo "Y4dev mobilenetv3_small $(date '+%T')"
python scenario_lead.py --model mobilenetv3_small --dev --seeds 93 --runtimes announced2-yield-lead --tdir traces_lead_dev \
    > results/lead_dev_mobilenetv3_small_rerun.log 2>&1
L=$(leftovers); echo "co-tenants left at the end: ${L:-none}"; [ -z "$L" ] || kill -9 $L
bash clocks.sh
echo Q16D3DONE
