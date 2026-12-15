#!/bin/bash
cd ~/edgeadart; source ~/edgeadart/env.sh
want="cpu_max 1728000 gpu performance 1020000000 emc_max 3199000000"
[ "$(bash clocks.sh)" = "$want" ] || { echo "clocks not MAXN: $(bash clocks.sh)"; exit 1; }
echo "MAXN clocks seen $(date '+%F %T %Z')"
[ -e results/y7_rule.json ] && { echo "results/y7_rule.json exists"; exit 1; }
md5sum with_ext.py yield_calib7.py y7_rule.py scenario_y7.py analyze_y7.py yieldrt6.py yield_cells6.py yieldrt.py \
    yield_cells.py yield_probe.py cotenant_probe.py cotenant_hint.py cotenant_lead.py cotenant_y.py controllers_yield3.py \
    scenario_yield.py scenario_lead.py scenario_unseen.py analyze_yield3.py analyze_lead.py analyze_unseen.py \
    analyze_heldout.py analyze_r4.py controllers.py run.py edgert.py cotenant.py telemetry.py scenario.py scenario_r4.py \
    charac.py charac2.py charac3.py probe_heavy.py clocks.sh queue20d.sh queue20.sh results/y7_probe.jsonl \
    results/charac_yolov8s.jsonl results/charac2_yolov8s.jsonl results/charac3_yolov8s.jsonl \
    results/charac_yolo11s.jsonl results/charac2_yolo11s.jsonl results/charac3_yolo11s.jsonl \
    results/yield7_plan_20261029.txt > results/md5_queue20.txt
( while true; do echo "$(date '+%F %T') $(ps -o pid=,etime=,time=,rss=,comm= -C sunone_jetson,python3,gnome-shell | tr -s ' ' | tr '\n' ';')"; sleep 30; done ) > results/queue20_bg.log 2>&1 &
BG=$!
leftovers() { ps -eo pid=,args= | awk '$2 ~ /python/ && $3 ~ /^cotenant(_y|_lead|_jitter|_pair|_hint)?\.py$/ {print $1}'; }
[ -z "$(leftovers)" ] || { echo "co-tenants running before the start: $(leftovers)"; kill $BG; exit 1; }
for m in yolov8s yolo11s; do
    echo "calib $m $(date '+%T')"
    python with_ext.py yield_calib7.py --model $m > results/y7_calib_$m.log 2>&1 || echo "calib $m failed"
    L=$(leftovers); [ -z "$L" ] || { echo "killed after calib: $L"; kill -9 $L; }
done
python y7_rule.py yolo11n mobilenetv3_small efficientnet_lite0 yolov8n yolo11n_seg deit_tiny yolov8s yolo11s > results/y7_rule.log 2>&1
echo "rule exit $? $(date '+%T')"; cat results/y7_rule.log
MODELS="yolo11n mobilenetv3_small efficientnet_lite0 yolov8n yolo11n_seg deit_tiny yolov8s yolo11s"
for m in $MODELS; do
    echo "Y7 $m $(date '+%T')"
    python with_ext.py scenario_y7.py --model $m > results/scenario_y7_$m.log 2>&1 || echo "Y7 $m failed"
done
kill $BG
L=$(leftovers); echo "co-tenants left at the end: ${L:-none}"; [ -z "$L" ] || kill -9 $L
bash clocks.sh
echo Q20DONE
