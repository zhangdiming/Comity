#!/bin/bash
cd ~/edgeadart; source ~/edgeadart/env.sh
want="cpu_max 1497600 gpu performance 612000000 emc_max 2133000000"
until [ "$(bash clocks.sh)" = "$want" ]; do sleep 60; done
echo "15W limits seen $(date '+%F %T %Z')"
md5sum sat_pm.py breakdown.py charac_pm.py charac.py charac2.py charac3.py run.py edgert.py cotenant.py telemetry.py \
    clocks.sh queue12d.sh > results/md5_queue12d.txt
( while true; do echo "$(date '+%F %T') $(ps -o pid=,etime=,time=,rss=,comm= -C sunone_jetson,python3,gnome-shell | tr -s ' ' | tr '\n' ';')"; sleep 30; done ) > results/queue12d_bg.log 2>&1 &
BG=$!
MODELS="yolo11n mobilenetv3_small efficientnet_lite0 yolov8n yolo11n_seg deit_tiny"
for m in $MODELS; do
    python sat_pm.py --model $m --expect 15W > results/sat_pm15W_$m.log 2>&1
done
for m in $MODELS; do
    sat=$(python -c "import json; print(json.load(open('results/sat_pm15W_$m.json'))['sat'])") || { echo "no rate for $m"; continue; }
    echo "$m sat $sat $(date '+%T')"
    python charac_pm.py --model $m --expect 15W --sat $sat --tag 15Wrs > results/charac_pm15Wrs_$m.log 2>&1
done
kill $BG
bash clocks.sh
echo PM15RSDONE
