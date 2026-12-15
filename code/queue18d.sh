#!/bin/bash
cd ~/edgeadart; source ~/edgeadart/env.sh
want="cpu_max 1728000 gpu performance 1020000000 emc_max 3199000000"
[ "$(bash clocks.sh)" = "$want" ] || { echo "clocks not MAXN: $(bash clocks.sh)"; exit 1; }
echo "MAXN clocks seen $(date '+%F %T %Z')"
leftovers() { ps -eo pid=,args= | awk '$2 ~ /python/ && $3 ~ /^cotenant(_y|_lead|_jitter|_pair|_hint)?\.py$/ {print $1}'; }
[ -z "$(leftovers)" ] || { echo "co-tenants running before the start: $(leftovers)"; exit 1; }
ARMS="typed,yield,yield2,aimd@0.1:0.25,aimd@0.1:1.0,aimd@0.3:0.25,aimd@0.3:1.0"
for m in yolo11n efficientnet_lite0; do
    echo "dev $m $(date '+%T')"
    python yield_cells6.py --model $m --cotenants lat_gpu --loads 0.35,0.6 --reps 2 --arms $ARMS \
        --out results/y6dev_cells_$m.jsonl > results/y6dev_cells_$m.log 2>&1 || echo "dev $m FAILED"
done
echo "MPS smoke $(date '+%T')"
export CUDA_MPS_PIPE_DIRECTORY=$HOME/edgeadart/mps/pipe CUDA_MPS_LOG_DIRECTORY=$HOME/edgeadart/mps/log_y6dev
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
nvidia-cuda-mps-control -d || echo "MPS daemon FAILED"
for pr in low eq; do
    [ $pr = low ] && export CUDA_MPS_CLIENT_PRIORITY=1 || export CUDA_MPS_CLIENT_PRIORITY=0
    python yield_cells6.py --model yolo11n --cotenants lat_gpu --loads 0.6 --reps 1 --mps $pr \
        --out results/y6dev_mps_yolo11n.jsonl >> results/y6dev_mps_yolo11n.log 2>&1 || echo "mps $pr FAILED"
done
echo quit | nvidia-cuda-mps-control; sleep 2
grep -h "Priority level" $CUDA_MPS_LOG_DIRECTORY/server.log | sort | uniq -c
pgrep -a nvidia-cuda-mps || echo "no MPS process left"
unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY CUDA_MPS_CLIENT_PRIORITY
L=$(leftovers); echo "co-tenants left at the end: ${L:-none}"; [ -z "$L" ] || kill -9 $L
bash clocks.sh
echo Q18DDONE
