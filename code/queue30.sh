#!/bin/bash
cd ~/edgeadart || exit 1
source ~/edgeadart/env.sh
mkdir -p logs mps traces_r30_admit
GOV=/sys/devices/platform/17000000.gpu/devfreq_dev/governor
[ -f "$GOV" ] || GOV=/sys/devices/platform/17000000.gpu/devfreq/17000000.gpu/governor
LOG=logs/queue30.log

svc() { echo "edge-rag-model $(systemctl --user is-active edge-rag-model.service 2>/dev/null || echo inactive) sunone-web $(systemctl --user is-active sunone-web.service 2>/dev/null || echo inactive)"; }
orphans() { ps -u nano -o pid=,args= | awk '$2 ~ /python/ && $3 ~ /^(cotenant|cotenant_hint|cotenant_lead|cotenant_y|cotenant_drift|betenant_log)\.py$/ {print $1}'; }

md5sum calib_r30.py scenario_r30.py analyze_r30.py queue30.sh \
    results/r30_plan_20261206.txt \
    yieldrt11.py busytrack.c libbusytrack.so yieldrt10.py controllers_yield10.py \
    yieldrt9.py yieldrt8.py yieldrt6.py yieldrt.py yield_cells.py yield_cells6.py \
    scenario.py scenario_r4.py scenario_lead.py scenario_unseen.py \
    fixed_design.py with_ext.py with_ext2.py \
    cotenant.py cotenant_hint.py cotenant_lead.py cotenant_y.py cotenant_probe.py \
    controllers.py run.py edgert.py telemetry.py charac.py calib_r28.py clocks.sh env.sh \
    > results/md5_queue30.txt

( while true; do echo "$(date '+%F %T') $(ps -o pid=,user=,etime=,time=,rss=,comm= -C sunone_jetson,python3,python,gnome-shell,llama-server,nvidia-cuda-mps 2>/dev/null | tr -s ' ' | tr '\n' ';')"; sleep 30; done ) > logs/queue30_bg.log 2>&1 &
BG=$!
date "+%F %T start R30, $(svc), $(nvpmodel -q 2>/dev/null | head -1), $(bash clocks.sh)" >> $LOG

left=$(orphans); [ -n "$left" ] && { date "+%F %T killing pre-existing neighbours: $left" >> $LOG; kill -9 $left; sleep 3; }
pgrep -u nano -f nvidia-cuda-mps > /dev/null && { echo quit | nvidia-cuda-mps-control 2>/dev/null; sleep 2; }

gate() {
  while [ "$(systemctl --user is-active edge-rag-model.service 2>/dev/null)" = active ]; do
    date "+%F %T $1 waits: edge-rag-model active" >> $LOG; sleep 60; done
  [ "$(cat $GOV)" = nvhost_podgov ] || { date "+%F %T governor changed: $(cat $GOV), stop" >> $LOG; kill $BG; exit 2; }
  left=$(orphans); [ -n "$left" ] && { echo "killed leftover neighbours $left" >> $LOG; kill -9 $left; sleep 3; }
}

step() {
  local name=$1; shift
  [ -f logs/done30_$name ] && { echo "$name done before, skipped" >> $LOG; return 0; }
  for try in 1 2; do
    gate "$name"
    date "+%F %T $name try $try $(bash clocks.sh) $(svc)" >> $LOG
    "$@" >> logs/r30_$name.log 2>&1; rc=$?
    echo "$(date '+%F %T') $name exit $rc" >> $LOG
    left=$(orphans); [ -n "$left" ] && { echo "killed leftover neighbours $left" >> $LOG; kill -9 $left; sleep 3; }
    [ $rc -eq 0 ] && { touch logs/done30_$name; return 0; }
  done
  return 1
}

mps_on() {
  export CUDA_MPS_PIPE_DIRECTORY=$1 CUDA_MPS_LOG_DIRECTORY=$2 CUDA_MPS_CLIENT_PRIORITY=1
  rm -rf "$1"; mkdir -p "$1" "$2"
  nvidia-cuda-mps-control -d || { date "+%F %T MPS daemon FAILED" >> $LOG; return 1; }
  sleep 1
}

mps_off() {
  echo quit | nvidia-cuda-mps-control >> $LOG 2>&1 || true
  sleep 2
  echo "$(date '+%F %T') MPS priorities: $(grep -h 'Priority level' "$CUDA_MPS_LOG_DIRECTORY"/server.log 2>/dev/null | sed 's/.*is: //' | sort | uniq -c | tr -s ' ' | tr '\n' ';')" >> $LOG
  pgrep -u nano -a nvidia-cuda-mps >> $LOG && { pkill -9 -u nano -f nvidia-cuda-mps; sleep 2; }
  unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY CUDA_MPS_CLIENT_PRIORITY
}

step calib python with_ext2.py calib_r30.py || { date "+%F %T calib failed" >> $LOG; kill $BG; exit 3; }
md5sum results/r30_calib.json >> results/md5_queue30.txt

for m in mobilenetv3_small efficientnet_lite0 deit_tiny yolov8n yolo11n yolo11n_seg yolov8n_seg yolov8s yolo11s; do
  step tl_$m python with_ext2.py scenario_r30.py --model $m --seeds 71,72,73 --skip-existing || { date "+%F %T tl_$m failed" >> $LOG; kill $BG; exit 4; }
done

for m in mobilenetv3_small efficientnet_lite0 deit_tiny yolov8n yolo11n yolo11n_seg yolov8n_seg yolov8s yolo11s; do
  if [ ! -f logs/done30_mps_$m ]; then
    mps_on "$HOME/edgeadart/mps/pipe30_$m" "$HOME/edgeadart/mps/log_r30_$m" || { date "+%F %T mps_on $m failed" >> $LOG; kill $BG; exit 5; }
    step mps_$m python with_ext2.py scenario_r30.py --model $m --mps low --seeds 71,72,73 --skip-existing || { mps_off; date "+%F %T mps_$m failed" >> $LOG; kill $BG; exit 5; }
    mps_off
  else
    echo "mps_$m done before, skipped" >> $LOG
  fi
done

step analyze python analyze_r30.py || { date "+%F %T analyze failed" >> $LOG; kill $BG; exit 6; }

md5sum results/r30_calib.json results/r30_admit_stats.jsonl results/r30_summary.json > results/md5_r30_results.txt

kill $BG 2>/dev/null || true
left=$(orphans); echo "neighbours left at the end: ${left:-none}" >> $LOG; [ -z "$left" ] || kill -9 $left
date "+%F %T done R30, $(svc), $(bash clocks.sh)" >> $LOG
touch QUEUE30_DONE
