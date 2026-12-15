#!/bin/bash
cd ~/edgeadart; source ~/edgeadart/env.sh
want="cpu_max 1728000 gpu performance 1020000000 emc_max 3199000000"
[ "$(bash clocks.sh)" = "$want" ] || { echo "clocks not MAXN: $(bash clocks.sh)"; exit 1; }
echo "MAXN clocks seen $(date '+%F %T %Z')"
md5sum yieldrt.py cotenant_hint.py cotenant_y.py yield_cells.py yield_probe.py controllers_yield.py scenario_yield.py \
    analyze_yield_cells.py analyze_yield_tl.py controllers.py run.py edgert.py cotenant.py cotenant_probe.py telemetry.py \
    charac.py charac2.py scenario.py scenario_r4.py scenario_heldout.py scenario_heavy.py analyze_r4.py analyze_heldout.py \
    clocks.sh queue13.sh results/yield_plan_20261026.txt > results/md5_queue13.txt
( while true; do echo "$(date '+%F %T') $(ps -o pid=,etime=,time=,rss=,comm= -C sunone_jetson,python3,gnome-shell | tr -s ' ' | tr '\n' ';')"; sleep 30; done ) > results/queue13_bg.log 2>&1 &
BG=$!
MODELS="yolo11n mobilenetv3_small efficientnet_lite0 yolov8n yolo11n_seg deit_tiny"
for m in $MODELS; do
    echo "Y1 $m $(date '+%T')"
    python yield_cells.py --model $m > results/yield_cells_$m.log 2>&1
done
echo "Y1DONE $(date '+%T')"
for m in $MODELS; do
    echo "Y2 $m $(date '+%T')"
    python scenario_yield.py --model $m > results/scenario_yield_$m.log 2>&1
done
kill $BG
bash clocks.sh
echo Q13DONE
