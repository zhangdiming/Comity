#!/bin/bash
cd ~/edgeadart || exit 1
source ~/edgeadart/env.sh

gcc -O2 -shared -fPIC -pthread busytrack.c -o libbusytrack.so -lm || exit 10
gcc -O2 -pthread memhog.c -o memhog || exit 10

if [ "$1" = "--smoke" ]; then
  rm -f results/r28_calib_smoke.json results/smoke_r28*.jsonl
  rm -rf traces_r28_smoke
  python with_ext2.py calib_r28.py --smoke || exit 11
  python with_ext2.py scenario_r28.py --regime overload --model mobilenetv3_small --smoke || exit 12
  python with_ext2.py scenario_r28.py --regime dvfs_sat --model yolo11n --smoke || exit 13
  python with_ext2.py cells_r28.py --part be_gen --smoke || exit 14
  python with_ext2.py cells_r28.py --part pred_rule --smoke || exit 15
  python with_ext2.py cells_r28.py --part dram_hog --smoke || exit 16
  echo "SMOKE_R28_OK"
  exit 0
fi

mkdir -p logs traces_r28_overload traces_r28_dvfs_sat
LOG=logs/queue28.log

svc() { echo "edge-rag-model $(systemctl --user is-active edge-rag-model.service) sunone-web $(systemctl --user is-active sunone-web.service)"; }
orphans() { ps -u nano -o pid=,args= | awk '($2 ~ /python/ && $3 ~ /^(cotenant|cotenant_hint|cotenant_lead|cotenant_drift|betenant_log)\.py$/) || $2 ~ /memhog/ {print $1}'; }

left=$(orphans); [ -n "$left" ] && { kill -9 $left 2>/dev/null; sleep 2; }
pgrep -u nano -f nvidia-cuda-mps > /dev/null && { date "+%F %T MPS running before start, stop" >> $LOG; exit 1; }

md5sum busytrack.c memhog.c yieldrt11.py calib_r28.py scenario_r28.py cells_r28.py analyze_r28.py \
    queue28.sh results/r28_plan_20261205.txt yieldrt10.py controllers_yield10.py yieldrt9.py yieldrt8.py \
    yieldrt6.py yieldrt.py controllers_yield3.py controllers_yield.py controllers.py fixed_design.py \
    with_ext2.py cotenant_hint.py cotenant_lead.py cotenant.py run.py edgert.py telemetry.py > results/md5_queue28.txt

( n=0; while true; do echo "$(date '+%F %T') $(ps -o pid=,user=,etime=,time=,rss=,comm= -C sunone_jetson,python3,python,gnome-shell,llama-server,nvidia-cuda-mps,memhog | tr -s ' ' | tr '\n' ';')" >> logs/queue28_bg.log 2>&1; n=$((n+1)); [ $((n%2)) -eq 0 ] && echo "$(date '+%F %T') alive: $(tail -n 1 $LOG 2>/dev/null)"; sleep 30; done ) &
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
  [ -f logs/done28_$name ] && { echo "$name done before, skipped" >> $LOG; return 0; }
  for try in 1 2; do
    gate "$name"
    date "+%F %T $name try $try $(bash clocks.sh) $(svc)" | tee -a $LOG
    "$@" >> logs/r28_$name.log 2>&1; rc=$?
    echo "$(date '+%H:%M:%S') $name exit $rc" | tee -a $LOG
    left=$(orphans); [ -n "$left" ] && { echo "killed leftover neighbours $left" >> $LOG; kill -9 $left 2>/dev/null; sleep 2; }
    [ $rc -eq 0 ] && { touch logs/done28_$name; return 0; }
  done
  return 1
}

step calib python with_ext2.py calib_r28.py || { date "+%F %T calib failed" >> $LOG; exit 2; }
md5sum results/r28_calib.json >> results/md5_queue28.txt

step overload_mb python with_ext2.py scenario_r28.py --regime overload --model mobilenetv3_small --seeds 51,52,53,54,55 --skip-existing || exit 3

for m in mobilenetv3_small efficientnet_lite0 deit_tiny yolov8n yolo11n yolov8s yolo11s yolo11n_seg yolov8n_seg; do
  step dvfs_$m python with_ext2.py scenario_r28.py --regime dvfs_sat --model $m --seeds 51,52,53,54,55 --skip-existing || exit 4
done

step be_gen python with_ext2.py cells_r28.py --part be_gen || exit 5

step pred_rule python with_ext2.py cells_r28.py --part pred_rule || exit 6

step dram_hog python with_ext2.py cells_r28.py --part dram_hog || exit 7

python analyze_r28.py > logs/r28_analysis.log 2>&1 || exit 8
md5sum results/r28_calib.json results/r28_overload_stats.jsonl results/r28_dvfs_sat_stats.jsonl \
    results/r28_be_gen_cells.jsonl results/r28_pred_rule_cells.jsonl results/r28_dram_hog_cells.jsonl \
    results/r28_summary.json > results/md5_r28_results.txt
date "+%F %T done, $(svc), $(bash clocks.sh)" >> $LOG
touch QUEUE28_DONE
