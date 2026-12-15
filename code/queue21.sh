#!/bin/bash
cd ~/edgeadart || exit 1
source ~/edgeadart/env.sh
mkdir -p logs
GOV=/sys/devices/platform/17000000.gpu/devfreq_dev/governor
LOG=logs/queue21.log
want="cpu_max 1728000 gpu performance 1020000000 emc_max 3199000000"
while [ ! -f GO_R21 ] || [ "$(cat $GOV)" != performance ]; do sleep 30; done
[ "$(bash clocks.sh)" = "$want" ] || { date "+%F %T clocks not MAXN: $(bash clocks.sh), stop" >> $LOG; exit 1; }
svc() { echo "edge-rag-model $(systemctl --user is-active edge-rag-model.service) sunone-web $(systemctl --user is-active sunone-web.service)"; }
orphans() { ps -eo pid=,args= | awk '$2 ~ /python/ && $3 ~ /^(cotenant|cotenant_hint|betenant_log)\.py$/ {print $1}'; }
md5sum yieldrt8.py yield_cells8.py charac8.py r21b_freeze.py analyze_r21.py results/r21b_frozen.json yieldrt6.py \
    yield_cells6.py yieldrt.py yield_cells.py yield_probe.py cotenant_hint.py cotenant.py cotenant_probe.py betenant_log.py \
    controllers.py run.py edgert.py telemetry.py charac.py charac2.py charac3.py charac7.py scenario.py scenario_r4.py \
    analyze_c019.py analyze_yield_cells.py clocks.sh env.sh queue21.sh results/r21_plan_20261126.txt > results/md5_queue21.txt
( while true; do echo "$(date '+%F %T') $(ps -o pid=,etime=,time=,rss=,comm= -C sunone_jetson,python3,python,gnome-shell,llama-server | tr -s ' ' | tr '\n' ';')"; sleep 30; done ) > logs/queue21_bg.log 2>&1 &
BG=$!
date "+%F %T start, $(svc), $(nvpmodel -q 2>/dev/null | head -1), $(bash clocks.sh)" >> $LOG
left=$(orphans); [ -n "$left" ] && { date "+%F %T co-tenants running before the start: $left, stop" >> $LOG; kill $BG; exit 1; }
gate() {
  while [ "$(systemctl --user is-active edge-rag-model.service)" = active ]; do
    date "+%F %T $1 waits: edge-rag-model active" >> $LOG; sleep 60; done
  [ "$(cat $GOV)" = performance ] || { date "+%F %T governor changed: $(cat $GOV), stop" >> $LOG; kill $BG; exit 2; }
  left=$(orphans); [ -n "$left" ] && { echo "killed leftover co-tenants $left" >> $LOG; kill -9 $left; sleep 5; }
}
for m in yolo11n mobilenetv3_small efficientnet_lite0 yolov8n yolo11n_seg deit_tiny; do
  gate "A $m"
  if [ -s results/r21a_cells_$m.jsonl ]; then echo "A $m exists, skipped" >> $LOG; continue; fi
  for try in 1 2; do
    date "+%F %T A $m try $try $(bash clocks.sh) $(svc)" >> $LOG
    python yield_cells8.py --model $m >> logs/r21a_$m.log 2>&1; rc=$?
    echo "exit $rc" >> $LOG
    left=$(orphans); [ -n "$left" ] && { echo "killed leftover co-tenants $left" >> $LOG; kill -9 $left; sleep 5; }
    [ $rc -eq 0 ] && break
    mv results/r21a_cells_$m.jsonl results/r21a_cells_$m.crashed$try.jsonl 2>/dev/null
  done
done
for m in deit_tiny efficientnet_lite0 mobilenetv3_small yolo11n yolo11n_seg yolov8n; do
  gate "B $m"
  if [ -s results/r21b_frozen_$m.jsonl ]; then echo "B $m exists, skipped" >> $LOG; continue; fi
  for try in 1 2; do
    date "+%F %T B $m try $try $(bash clocks.sh) $(svc)" >> $LOG
    python charac8.py --model $m >> logs/r21b_$m.log 2>&1; rc=$?
    echo "exit $rc" >> $LOG
    left=$(orphans); [ -n "$left" ] && { echo "killed leftover co-tenants $left" >> $LOG; kill -9 $left; sleep 5; }
    [ $rc -eq 0 ] && break
    mv results/r21b_frozen_$m.jsonl results/r21b_frozen_$m.crashed$try.jsonl 2>/dev/null
  done
done
kill $BG
left=$(orphans); echo "co-tenants left at the end: ${left:-none}" >> $LOG; [ -z "$left" ] || kill -9 $left
date "+%F %T done, $(svc), $(bash clocks.sh)" >> $LOG
touch QUEUE21_DONE
