#!/bin/bash
cd ~/edgeadart || exit 1
source ~/miniconda3/etc/profile.d/conda.sh && conda activate edgeadart
mkdir -p logs
GOV=/sys/devices/platform/17000000.gpu/devfreq_dev/governor
LOG=logs/queue_c019.log
while [ ! -f GO_C019 ] || [ "$(cat $GOV)" != performance ]; do sleep 30; done
svc() { echo "edge-rag-model $(systemctl --user is-active edge-rag-model.service) sunone-web $(systemctl --user is-active sunone-web.service)"; }
orphans() { ps -eo pid=,args= | awk '$3 ~ /^(cotenant|betenant_log)/ {print $1}'; }
date "+%F %T start, $(svc), $(nvpmodel -q 2>/dev/null | head -1)" >> $LOG
rot=0
for m in deit_tiny efficientnet_lite0 mobilenetv3_small yolo11n yolo11n_seg yolov8n; do
  while [ "$(systemctl --user is-active edge-rag-model.service)" = active ]; do
    date "+%F %T $m waits: edge-rag-model active" >> $LOG; sleep 60; done
  [ "$(cat $GOV)" = performance ] || { date "+%F %T governor changed: $(cat $GOV), stop" >> $LOG; exit 2; }
  left=$(orphans); [ -n "$left" ] && { echo "killed leftover co-tenants $left" >> $LOG; kill $left; sleep 5; }
  if [ -s results/charac7_$m.jsonl ]; then echo "$m exists, skipped" >> $LOG; rot=$((rot + 1)); continue; fi
  for try in 1 2; do
    date "+%F %T $m rot $rot try $try $(bash clocks.sh) $(svc)" >> $LOG
    python charac7.py --model $m --rot $rot >> logs/c019_$m.log 2>&1; rc=$?
    echo "exit $rc" >> $LOG
    left=$(orphans); [ -n "$left" ] && { echo "killed leftover co-tenants $left" >> $LOG; kill $left; sleep 5; }
    [ $rc -eq 0 ] && break
    mv results/charac7_$m.jsonl results/charac7_$m.crashed$try.jsonl 2>/dev/null
  done
  rot=$((rot + 1))
done
date "+%F %T done, $(svc)" >> $LOG
touch QUEUE_C019_DONE
