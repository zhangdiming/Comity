#!/bin/bash
cd ~/edgeadart; source ~/edgeadart/env.sh
want="cpu_max 1728000 gpu performance 1020000000 emc_max 3199000000"
[ "$(bash clocks.sh)" = "$want" ] || { echo "clocks not MAXN: $(bash clocks.sh)"; exit 1; }
echo "MAXN clocks seen $(date '+%F %T %Z')"
md5sum yieldrt.py cotenant_y.py cotenant_lead.py yield_cells.py controllers_yield.py controllers_yield3.py \
    controllers_yield4.py scenario_yield.py scenario_yield3.py scenario_yield4.py scenario_lead.py analyze_yield3.py \
    analyze_yield4.py analyze_lead.py analyze_y3_loss.py analyze_y3_tail.py controllers.py run.py edgert.py cotenant.py \
    telemetry.py scenario.py scenario_r4.py scenario_heldout.py scenario_heavy.py analyze_r4.py analyze_heldout.py check_phase0_power.py \
    clocks.sh queue16.sh results/yield4_plan_20261027.txt results/lead_dev_contamination.txt > results/md5_queue16.txt
( while true; do echo "$(date '+%F %T') $(ps -o pid=,etime=,time=,rss=,comm= -C sunone_jetson,python3,gnome-shell | tr -s ' ' | tr '\n' ';')"; sleep 30; done ) > results/queue16_bg.log 2>&1 &
BG=$!
leftovers() { ps -eo pid=,args= | awk '$2 ~ /python/ && $3 ~ /^cotenant(_y|_lead)?\.py$/ {print $1}'; }
[ -z "$(leftovers)" ] || { echo "co-tenants running before the start: $(leftovers)"; kill $BG; exit 1; }
MODELS="yolo11n mobilenetv3_small efficientnet_lite0 yolov8n yolo11n_seg deit_tiny"
for m in $MODELS; do
    echo "Y4 $m $(date '+%T')"
    python scenario_lead.py --model $m > results/scenario_lead_$m.log 2>&1
done
kill $BG
L=$(leftovers); echo "co-tenants left at the end: ${L:-none}"; [ -z "$L" ] || kill -9 $L
bash clocks.sh
echo Q16DONE
