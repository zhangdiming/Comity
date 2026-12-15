#!/bin/bash
cd ~/edgeadart || exit 1
source ~/edgeadart/env.sh

if [ "$1" = "--smoke" ]; then
  rm -f results/r29_calib_smoke.json results/smoke_r29*.jsonl
  rm -rf traces_r29_smoke
  python with_ext2.py calib_r29.py --smoke || exit 11
  python with_ext2.py scenario_r29.py --model yolov8s --smoke || exit 12
  python with_ext2.py dram_r29.py --smoke || exit 13
  echo "SMOKE_R29_OK"
  exit 0
fi

mkdir -p logs traces_r29_coloc
LOG=logs/queue29.log

svc() { echo "edge-rag-model $(systemctl --user is-active edge-rag-model.service) sunone-web $(systemctl --user is-active sunone-web.service)"; }
orphans() { ps -u nano -o pid=,args= | awk '($2 ~ /python/ && $3 ~ /^(cotenant|cotenant_hint|cotenant_lead|cotenant_drift|betenant_log)\.py$/) || $2 ~ /memhog/ {print $1}'; }

left=$(orphans); [ -n "$left" ] && { kill -9 $left 2>/dev/null; sleep 2; }
pgrep -u nano -f nvidia-cuda-mps > /dev/null && { date "+%F %T MPS running before start, stop" >> $LOG; exit 1; }

md5sum calib_r29.py scenario_r29.py dram_r29.py analyze_r29.py queue29.sh results/r29_plan_20261205.txt \
    busytrack.c memhog.c yieldrt11.py yieldrt10.py controllers_yield10.py yieldrt9.py yieldrt8.py \
    yieldrt6.py yieldrt.py controllers_yield3.py controllers_yield.py controllers.py fixed_design.py \
    with_ext2.py cotenant_hint.py cotenant_lead.py cotenant.py run.py edgert.py telemetry.py > results/md5_queue29.txt

( n=0; while true; do echo "$(date '+%F %T') $(ps -o pid=,user=,etime=,time=,rss=,comm= -C sunone_jetson,python3,python,gnome-shell,llama-server,nvidia-cuda-mps,memhog | tr -s ' ' | tr '\n' ';')" >> logs/queue29_bg.log 2>&1; n=$((n+1)); [ $((n%2)) -eq 0 ] && echo "$(date '+%F %T') alive: $(tail -n 1 $LOG 2>/dev/null)"; sleep 30; done ) &
BG=$!
trap 'kill $BG 2>/dev/null' EXIT

date "+%F %T start, $(svc), $(bash clocks.sh)" >> $LOG

gate() {
  while [ "$(systemctl --user is-active edge-rag-model.service)" = active ]; do
    date "+%F %T $1 waits: edge-rag-model active" >> $LOG; sleep 30; done
  left=$(orphans); [ -n "$left" ] && { echo "killed leftover neighbours $left" >> $LOG; kill -9 $left 2>/dev/null; sleep 2; }
}

step() {
  local name=$1; shift
  [ -f logs/done29_$name ] && { echo "$name done before, skipped" >> $LOG; return 0; }
  for try in 1 2; do
    gate "$name"
    date "+%F %T $name try $try $(bash clocks.sh) $(svc)" | tee -a $LOG
    "$@" >> logs/r29_$name.log 2>&1; rc=$?
    echo "$(date '+%H:%M:%S') $name exit $rc" | tee -a $LOG
    left=$(orphans); [ -n "$left" ] && { echo "killed leftover neighbours $left" >> $LOG; kill -9 $left 2>/dev/null; sleep 2; }
    [ $rc -eq 0 ] && { touch logs/done29_$name; return 0; }
  done
  return 1
}

step calib python with_ext2.py calib_r29.py || { date "+%F %T calib failed" >> $LOG; exit 2; }
md5sum results/r29_calib.json >> results/md5_queue29.txt

for m in mobilenetv3_small efficientnet_lite0 deit_tiny yolov8n yolo11n yolov8s yolo11s; do
  step coloc_$m python with_ext2.py scenario_r29.py --model $m --seeds 61,62,63 --skip-existing || exit 3
done

step dram_matched python with_ext2.py dram_r29.py || exit 4

python analyze_r29.py > logs/r29_analysis.log 2>&1 || exit 5
md5sum results/r29_calib.json results/r29_coloc_stats.jsonl results/r29_dram_matched.jsonl \
    results/r29_summary.json > results/md5_r29_results.txt
date "+%F %T done, $(svc), $(bash clocks.sh)" >> $LOG
touch QUEUE29_DONE
