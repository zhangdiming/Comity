#!/bin/bash
cd ~/edgeadart; source ~/edgeadart/env.sh
leftovers() { ps -eo pid=,args= | awk '$2 ~ /python/ && $3 ~ /^(cotenant(_y|_lead|_jitter|_pair|_hint)?|demo_mpsfault)\.py$/ {print $1}'; }
[ -z "$(leftovers)" ] || { echo "co-tenants running before the start: $(leftovers)"; exit 1; }
echo "clocks: $(bash clocks.sh) $(date '+%F %T %Z')"
if [ "$1" = smoke ]; then
    python demo_mpsfault.py --smoke --reps 1 > results/mpsfault_smoke.log 2>&1 || echo "smoke FAILED"
else
    want="cpu_max 1728000 gpu performance 1020000000 emc_max 3199000000"
    until [ "$(bash clocks.sh)" = "$want" ]; do sleep 30; done
    echo "MAXN clocks seen $(date '+%F %T %Z')"
    md5sum demo_mpsfault.py cotenant_hint.py cotenant.py yieldrt.py yieldrt6.py yield_cells.py yield_cells6.py controllers.py \
        charac.py edgert.py clocks.sh queue_mpsfault.sh results/mpsfault_plan_20261124.txt > results/md5_queue_mpsfault.txt
    python demo_mpsfault.py --reps 3 > results/mpsfault_demo.log 2>&1 || echo "demo FAILED"
fi
L=$(leftovers); [ -z "$L" ] || { echo "leftover processes: $L"; kill -9 $L; }
pgrep -a -u $(id -u) -x nvidia-cuda-mps && echo "MPS process left"
echo "done $(date '+%F %T %Z')"
