#!/bin/bash
cd ~/edgeadart; source ~/edgeadart/env.sh
want="cpu_max 1728000 gpu performance 1020000000 emc_max 3199000000"
[ "$(bash clocks.sh)" = "$want" ] || { echo "clocks not MAXN: $(bash clocks.sh)"; exit 1; }
echo "MAXN clocks seen $(date '+%F %T %Z')"
md5sum cotenant_jitter.py cotenant_pair.py scenario_unseen.py analyze_unseen.py cotenant_lead.py scenario_lead.py yieldrt.py \
    controllers_yield3.py run.py cotenant.py queue17d.sh > results/md5_queue17d.txt
leftovers() { ps -eo pid=,args= | awk '$2 ~ /python/ && $3 ~ /^cotenant(_y|_lead|_jitter|_pair)?\.py$/ {print $1}'; }
[ -z "$(leftovers)" ] || { echo "co-tenants running before the start: $(leftovers)"; exit 1; }
python scenario_unseen.py --model yolo11n --smoke --tdir traces_unseen_smoke > results/unseen_smoke_yolo11n.log 2>&1
echo "scenario exit $?"
python analyze_unseen.py --smoke > results/unseen_smoke_check.log 2>&1
echo "check exit $?"
L=$(leftovers); echo "co-tenants left at the end: ${L:-none}"; [ -z "$L" ] || kill -9 $L
bash clocks.sh
echo Q17DDONE
