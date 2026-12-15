#!/bin/bash
cd ~/edgeadart; source ~/edgeadart/env.sh
want="cpu_max 1728000 gpu performance 1020000000 emc_max 3199000000"
[ "$(bash clocks.sh)" = "$want" ] || { echo "clocks not MAXN: $(bash clocks.sh)"; exit 1; }
echo "MAXN clocks seen $(date '+%F %T %Z')"
md5sum with_ext.py acc_eval.py probe_heavy.py charac.py charac2.py charac3.py edgert.py run.py cotenant.py telemetry.py \
    scenario.py clocks.sh queue19.sh > results/md5_queue19.txt
( while true; do echo "$(date '+%F %T') $(ps -o pid=,etime=,time=,rss=,comm= -C sunone_jetson,python3,gnome-shell | tr -s ' ' | tr '\n' ';')"; sleep 30; done ) > results/queue19_bg.log 2>&1 &
BG=$!
leftovers() { ps -eo pid=,args= | awk '$2 ~ /python/ && $3 ~ /^cotenant(_y|_lead|_jitter|_pair|_hint)?\.py$/ {print $1}'; }
[ -z "$(leftovers)" ] || { echo "co-tenants running before the start: $(leftovers)"; kill $BG; exit 1; }
echo "probe $(date '+%T')"
python probe_heavy.py yolov8n_fp32:30 yolo11n_fp32:30 efficientnet_lite0_fp32:60 mobilenetv3_small_fp32:90 yolov8s_fp16:40 \
    yolo11s_fp16:25 yolo11n_seg_fp16:20 efficientnet_lite0_fp16:60 yolov8n_fp16:40 deit_tiny_fp16:80 > results/y7_probe.jsonl 2> results/y7_probe.log
for m in yolov8s yolo11s; do
    echo "charac $m $(date '+%T')"
    python with_ext.py charac.py --model $m > results/charac_$m.log 2>&1 || { echo "charac $m failed"; break; }
    python with_ext.py charac2.py --model $m > results/charac2_$m.log 2>&1 || { echo "charac2 $m failed"; break; }
    python with_ext.py charac3.py --model $m > results/charac3_$m.log 2>&1 || { echo "charac3 $m failed"; break; }
done
for m in yolo11n mobilenetv3_small efficientnet_lite0 yolov8n yolo11n_seg deit_tiny; do
    [ -d data/acc/coco ] && [ -d data/acc/inette ] || { echo "no accuracy data"; break; }
    echo "acc $m $(date '+%T')"
    python acc_eval.py $m > results/acc_$m.log 2>&1 || echo "acc $m failed"
done
kill $BG
L=$(leftovers); echo "co-tenants left at the end: ${L:-none}"; [ -z "$L" ] || kill -9 $L
bash clocks.sh
echo Q19DONE
