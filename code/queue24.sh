#!/bin/bash
cd ~/edgeadart || exit 1
source ~/edgeadart/env.sh
mkdir -p logs mps
GOV=/sys/devices/platform/17000000.gpu/devfreq_dev/governor
LOG=logs/queue24.log
want="cpu_max 1728000 gpu performance 1020000000 emc_max 3199000000"
while [ ! -f GO_R24 ] || [ "$(cat $GOV)" != performance ]; do sleep 30; done
[ "$(bash clocks.sh)" = "$want" ] || { date "+%F %T clocks not MAXN: $(bash clocks.sh), stop" >> $LOG; exit 1; }
svc() { echo "edge-rag-model $(systemctl --user is-active edge-rag-model.service) sunone-web $(systemctl --user is-active sunone-web.service)"; }
orphans() { ps -u nano -o pid=,args= | awk '$2 ~ /python/ && $3 ~ /^(cotenant|cotenant_hint|betenant_log)\.py$/ {print $1}'; }
md5sum yieldrt9.py yield_cells9.py yield_xuser9.py xuser_sup.py with_ext2.py export_seg9.py calib9.py r24_check.py \
    analyze_r24.py calib_neigh9.py explore_r23_cost.py yieldrt8.py yieldrt6.py yieldrt.py yield_cells.py \
    yield_cells6.py yield_calib7.py y7_rule.py with_ext.py cotenant_hint.py cotenant.py cotenant_probe.py controllers.py \
    run.py edgert.py telemetry.py charac.py charac2.py charac3.py scenario.py scenario_r4.py yield_probe.py clocks.sh \
    env.sh queue24.sh results/r24_plan_20261129.txt models/yolov8n_seg_fp16.engine > results/md5_queue24.txt
( while true; do echo "$(date '+%F %T') $(ps -o pid=,user=,etime=,time=,rss=,comm= -C sunone_jetson,python3,python,gnome-shell,llama-server,nvidia-cuda-mps | tr -s ' ' | tr '\n' ';')"; sleep 30; done ) > logs/queue24_bg.log 2>&1 &
BG=$!
date "+%F %T start, $(svc), $(nvpmodel -q 2>/dev/null | head -1), $(bash clocks.sh)" >> $LOG
left=$(orphans); [ -n "$left" ] && { date "+%F %T neighbours running before the start: $left, stop" >> $LOG; kill $BG; exit 1; }
pgrep -u nano -f nvidia-cuda-mps > /dev/null && { date "+%F %T an MPS process runs before the start, stop" >> $LOG; kill $BG; exit 1; }
gate() {
  while [ "$(systemctl --user is-active edge-rag-model.service)" = active ]; do
    date "+%F %T $1 waits: edge-rag-model active" >> $LOG; sleep 60; done
  [ "$(cat $GOV)" = performance ] || { date "+%F %T governor changed: $(cat $GOV), stop" >> $LOG; kill $BG; exit 2; }
  left=$(orphans); [ -n "$left" ] && { echo "killed leftover neighbours $left" >> $LOG; kill -9 $left; sleep 5; }
}
step() {
  local name=$1 out=$2; shift 2
  [ -f logs/done24_$name ] && { echo "$name done before, skipped" >> $LOG; return 0; }
  for try in 1 2; do
    gate "$name"
    date "+%F %T $name try $try $(bash clocks.sh) $(svc)" >> $LOG
    "$@" >> logs/r24_$name.log 2>&1; rc=$?
    echo "exit $rc" >> $LOG
    left=$(orphans); [ -n "$left" ] && { echo "killed leftover neighbours $left" >> $LOG; kill -9 $left; sleep 5; }
    [ $rc -eq 0 ] && { touch logs/done24_$name; return 0; }
    [ -n "$out" ] && mv $out ${out%.jsonl}.crashed$try.jsonl 2>/dev/null
  done
  return 1
}
mps_on() {
  export CUDA_MPS_PIPE_DIRECTORY=$1 CUDA_MPS_LOG_DIRECTORY=$2 CUDA_MPS_CLIENT_PRIORITY=1
  mkdir -p $1 $2; nvidia-cuda-mps-control -d || echo "$(date '+%T') MPS daemon FAILED" >> $LOG
}
mps_off() {
  echo quit | nvidia-cuda-mps-control; sleep 2
  echo "$(date '+%T') MPS priorities: $(grep -h 'Priority level' $CUDA_MPS_LOG_DIRECTORY/server.log 2>/dev/null | sed 's/.*is: //' | sort | uniq -c | tr -s ' ' | tr '\n' ';')" >> $LOG
  pgrep -u nano -a nvidia-cuda-mps >> $LOG && echo "MPS process left" >> $LOG
  unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY CUDA_MPS_CLIENT_PRIORITY
}
step calib "" python calib_neigh9.py || { date "+%F %T calibration failed, stop" >> $LOG; kill $BG; exit 3; }
md5sum r24_neigh.json results/r24_neigh_calib.json >> results/md5_queue24.txt
cp r24_neigh.json /var/tmp/comity_xuser/ 2>/dev/null
for m in yolo11n mobilenetv3_small efficientnet_lite0 yolov8n yolo11n_seg deit_tiny; do
  step c1_$m results/r24c1_cells_$m.jsonl python yield_cells9.py --model $m
  mps_on $HOME/edgeadart/mps/pipe24 $HOME/edgeadart/mps/log_r24_$m
  step c1mps_$m results/r24c1_mps_$m.jsonl python yield_cells9.py --model $m --mps low --out results/r24c1_mps_$m.jsonl
  mps_off
done
if pgrep -u normaluser -f xuser_sup.py > /dev/null; then
  for m in yolo11n deit_tiny efficientnet_lite0; do
    step c3_$m results/r24c3_xuser_$m.jsonl python yield_xuser9.py --model $m
    mkdir -p /var/tmp/comity_mps24/pipe; chmod 1777 /var/tmp/comity_mps24 /var/tmp/comity_mps24/pipe
    mps_on /var/tmp/comity_mps24/pipe $HOME/edgeadart/mps/log_r24c3_$m
    step c3mps_$m "" python yield_xuser9.py --model $m --mps low
    mps_off
  done
else
  date "+%F %T C3 skipped: no supervisor of the second user" >> $LOG
fi
m=yolov8n_seg
step c2_charac results/charac_$m.jsonl python with_ext2.py charac.py --model $m \
 && step c2_charac2 results/charac2_$m.jsonl python with_ext2.py charac2.py --model $m \
 && step c2_charac3 results/charac3_$m.jsonl python with_ext2.py charac3.py --model $m \
 && step c2_calib results/y7_calib_$m.jsonl python calib9.py --model $m \
 && step c2_check "" python with_ext2.py r24_check.py \
 && step c2_cells results/r24c1_cells_$m.jsonl python with_ext2.py yield_cells9.py --model $m \
 && { mps_on $HOME/edgeadart/mps/pipe24 $HOME/edgeadart/mps/log_r24_$m
      step c2mps results/r24c1_mps_$m.jsonl python with_ext2.py yield_cells9.py --model $m --mps low --out results/r24c1_mps_$m.jsonl
      mps_off; }
kill $BG
left=$(orphans); echo "neighbours left at the end: ${left:-none}" >> $LOG; [ -z "$left" ] || kill -9 $left
date "+%F %T done, $(svc), $(bash clocks.sh)" >> $LOG
touch QUEUE24_DONE
