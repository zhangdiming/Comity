#!/bin/bash
cd ~/edgeadart || exit 1
source ~/edgeadart/env.sh
if [ "$1" = "--smoke" ]; then
  rm -f results/r27_calib_smoke.json results/smoke_r27*.jsonl
  python with_ext2.py calib_r27.py --smoke || exit 11
  python with_ext2.py cells_r27.py --part drift --model yolo11n --smoke || exit 12
  python with_ext2.py scenario_r27.py --model mobilenetv3_small --runtimes fixed-no-yield,comity-full --smoke || exit 13
  echo "SMOKE_OK"
  exit 0
fi
mkdir -p logs traces_r27
LOG=logs/queue27.log

svc() { echo "edge-rag-model $(systemctl --user is-active edge-rag-model.service) sunone-web $(systemctl --user is-active sunone-web.service)"; }
orphans() { ps -u nano -o pid=,args= | awk '$2 ~ /python/ && $3 ~ /^(cotenant|cotenant_hint|cotenant_lead|cotenant_drift|betenant_log)\.py$/ {print $1}'; }

left=$(orphans); [ -n "$left" ] && { kill -9 $left 2>/dev/null; sleep 2; }
pgrep -u nano -f nvidia-cuda-mps > /dev/null && { date "+%F %T MPS running before start, stop" >> $LOG; exit 1; }

md5sum yieldrt10.py controllers_yield10.py cotenant_drift.py calib_r27.py cells_r27.py scenario_r27.py analyze_r27.py \
    queue27.sh results/r27_plan_20261202.txt yieldrt9.py yieldrt8.py yieldrt6.py yieldrt.py controllers_yield3.py \
    controllers_yield.py controllers.py fixed_design.py with_ext2.py cotenant_hint.py cotenant_lead.py cotenant.py \
    run.py edgert.py telemetry.py > results/md5_queue27.txt

( n=0; while true; do echo "$(date '+%F %T') $(ps -o pid=,user=,etime=,time=,rss=,comm= -C sunone_jetson,python3,python,gnome-shell,llama-server,nvidia-cuda-mps | tr -s ' ' | tr '\n' ';')" >> logs/queue27_bg.log 2>&1; n=$((n+1)); [ $((n%2)) -eq 0 ] && echo "$(date '+%F %T') alive: $(tail -n 1 $LOG 2>/dev/null)"; sleep 30; done ) &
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
  [ -f logs/done27_$name ] && { echo "$name done before, skipped" >> $LOG; return 0; }
  for try in 1 2; do
    gate "$name"
    date "+%F %T $name try $try $(bash clocks.sh) $(svc)" | tee -a $LOG
    "$@" >> logs/r27_$name.log 2>&1; rc=$?
    echo "$(date '+%H:%M:%S') $name exit $rc" | tee -a $LOG
    left=$(orphans); [ -n "$left" ] && { echo "killed leftover neighbours $left" >> $LOG; kill -9 $left 2>/dev/null; sleep 2; }
    [ $rc -eq 0 ] && { touch logs/done27_$name; return 0; }
  done
  return 1
}

step calib python with_ext2.py calib_r27.py || { date "+%F %T calib failed" >> $LOG; exit 2; }
md5sum results/r27_calib.json >> results/md5_queue27.txt

for m in mobilenetv3_small yolo11n; do
  step alg_$m python with_ext2.py cells_r27.py --part alg --model $m || exit 3
done

for m in yolo11n_seg yolov8n_seg; do
  step seg_$m python with_ext2.py cells_r27.py --part seg --model $m || exit 4
done

for m in yolo11n yolov8n deit_tiny; do
  step drift_$m python with_ext2.py cells_r27.py --part drift --model $m || exit 5
done

for m in mobilenetv3_small yolo11n; do
  step tl_$m python with_ext2.py scenario_r27.py --model $m --runtimes fixed-no-yield,noloop,naive-stack,comity-full --skip-existing || exit 6
done
for m in efficientnet_lite0 deit_tiny yolov8n yolov8s yolo11s; do
  step tl_$m python with_ext2.py scenario_r27.py --model $m --runtimes fixed-no-yield,noloop,comity-full --skip-existing || exit 6
done
for m in yolo11n_seg yolov8n_seg; do
  step tl_$m python with_ext2.py scenario_r27.py --model $m --runtimes fixed-no-yield,comity-full,comity-Gp90 --skip-existing || exit 6
done

python analyze_r27.py > logs/r27_analysis.log 2>&1 || exit 7
md5sum results/r27_calib.json results/r27_alg_cells.jsonl results/r27_seg_cells.jsonl results/r27_drift_cells.jsonl \
    results/r27_tl_stats.jsonl results/r27_summary.json > results/md5_r27_results.txt
date "+%F %T done, $(svc), $(bash clocks.sh)" >> $LOG
touch QUEUE27_DONE
