#!/bin/bash
cd ~/edgeadart; source ~/edgeadart/env.sh
want="cpu_max 1728000 gpu performance 1020000000 emc_max 3199000000"
[ "$(bash clocks.sh)" = "$want" ] || { echo "clocks not MAXN: $(bash clocks.sh)"; exit 1; }
echo "MAXN clocks seen $(date '+%F %T %Z')"
md5sum yieldrt6.py yield_cells6.py analyze_yield6.py yieldrt.py yield_cells.py yield_probe.py cotenant_hint.py cotenant.py \
    cotenant_probe.py controllers.py run.py edgert.py telemetry.py charac.py charac2.py scenario.py scenario_r4.py \
    analyze_yield_cells.py analyze_y6dev.py mps_probe.py clocks.sh queue18d.sh queue18.sh results/yield6_plan_20261028.txt \
    > results/md5_queue18.txt
( while true; do echo "$(date '+%F %T') $(ps -o pid=,etime=,time=,rss=,comm= -C sunone_jetson,python3,gnome-shell,nvidia-cuda-mps | tr -s ' ' | tr '\n' ';')"; sleep 30; done ) > results/queue18_bg.log 2>&1 &
BG=$!
leftovers() { ps -eo pid=,args= | awk '$2 ~ /python/ && $3 ~ /^cotenant(_y|_lead|_jitter|_pair|_hint)?\.py$/ {print $1}'; }
[ -z "$(leftovers)" ] || { echo "co-tenants running before the start: $(leftovers)"; kill $BG; exit 1; }
pgrep -f nvidia-cuda-mps > /dev/null && { echo "an MPS process is running before the start"; kill $BG; exit 1; }
MODELS="yolo11n mobilenetv3_small efficientnet_lite0 yolov8n yolo11n_seg deit_tiny"
CTS=(lat_h1 lat_h2 lat_h3 lat_h4)
i=0
for m in $MODELS; do
    echo "Y6 $m main $(date '+%T')"
    python yield_cells6.py --model $m > results/yield6_cells_$m.log 2>&1 || echo "Y6 $m main FAILED"
    L=$(leftovers); [ -z "$L" ] || { echo "leftover co-tenants after $m main: $L"; kill -9 $L; }
    echo "Y6 $m mps $(date '+%T')"
    export CUDA_MPS_PIPE_DIRECTORY=$HOME/edgeadart/mps/pipe CUDA_MPS_LOG_DIRECTORY=$HOME/edgeadart/mps/log_y6_$m
    mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
    nvidia-cuda-mps-control -d || echo "Y6 $m MPS daemon FAILED"
    k0=$((i % 4))
    for j in 0 1 2 3; do
        c=$(( (k0 + j) % 4 )); ct=${CTS[$c]}
        if [ $(( (i + c) % 2 )) -eq 0 ]; then prs="low eq"; else prs="eq low"; fi
        for pr in $prs; do
            [ $pr = low ] && export CUDA_MPS_CLIENT_PRIORITY=1 || export CUDA_MPS_CLIENT_PRIORITY=0
            python yield_cells6.py --model $m --cotenants $ct --mps $pr >> results/yield6_cells_${m}_mps.log 2>&1 \
                || echo "Y6 $m $ct mps $pr FAILED"
            L=$(leftovers); [ -z "$L" ] || { echo "leftover co-tenants after $m $ct $pr: $L"; kill -9 $L; }
        done
    done
    echo quit | nvidia-cuda-mps-control; sleep 2
    echo "Y6 $m priorities: $(grep -h 'Priority level' $CUDA_MPS_LOG_DIRECTORY/server.log | sed 's/.*is: //' | sort | uniq -c | tr -s ' ' | tr '\n' ';')"
    pgrep -a nvidia-cuda-mps && echo "MPS process left after $m"
    unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY CUDA_MPS_CLIENT_PRIORITY
    i=$((i + 1))
done
kill $BG
L=$(leftovers); echo "co-tenants left at the end: ${L:-none}"; [ -z "$L" ] || kill -9 $L
bash clocks.sh
echo Q18DONE
