#!/bin/bash
cd ~/edgeadart; source ~/edgeadart/env.sh
want="cpu_max 1728000 gpu performance 1020000000 emc_max 3199000000"
[ "$(bash clocks.sh)" = "$want" ] || { echo "clocks not MAXN: $(bash clocks.sh)"; exit 1; }
echo "MAXN clocks seen $(date '+%F %T %Z')"
md5sum with_ext.py yield_calib7.py y7_rule.py scenario_y7.py analyze_y7.py yieldrt6.py yield_cells6.py yieldrt.py \
    scenario_unseen.py scenario_lead.py controllers_yield3.py cotenant_lead.py cotenant_hint.py run.py cotenant.py \
    queue20d.sh > results/md5_queue20d.txt
leftovers() { ps -eo pid=,args= | awk '$2 ~ /python/ && $3 ~ /^cotenant(_y|_lead|_jitter|_pair|_hint)?\.py$/ {print $1}'; }
[ -z "$(leftovers)" ] || { echo "co-tenants running before the start: $(leftovers)"; exit 1; }
python with_ext.py yield_calib7.py --model yolov8s --cotenants lat_gpu --reps 1 --dur 2 --out results/y7_calib_smoke.jsonl > results/y7_calib_smoke.log 2>&1
echo "calib exit $?"
python with_ext.py scenario_y7.py --model yolov8s --smoke --tdir traces_y7_smoke > results/y7_smoke_yolov8s.log 2>&1
echo "scenario exit $?"
python with_ext.py scenario_y7.py --model yolov8s --neighbours > results/y7_neighbours_check.log 2>&1
echo "neighbours exit $?"
python analyze_y7.py --smoke > results/y7_smoke_check.log 2>&1
echo "check exit $?"
L=$(leftovers); echo "co-tenants left at the end: ${L:-none}"; [ -z "$L" ] || kill -9 $L
bash clocks.sh
echo Q20DDONE
