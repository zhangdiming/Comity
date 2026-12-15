#!/bin/bash
cd ~/edgeadart || exit 1
source ~/miniconda3/etc/profile.d/conda.sh && conda activate edgeadart
mkdir -p logs
GOV=/sys/devices/platform/17000000.gpu/devfreq_dev/governor
while [ ! -f GO_FD ] || [ "$(cat $GOV)" != performance ]; do sleep 30; done
restore() { systemctl --user start edge-rag-model.service edge-rag-web.service; date "+%F %T restored edge-rag" >> logs/queue_fd.log; }
trap restore EXIT
systemctl --user stop edge-rag-web.service edge-rag-model.service
date "+%F %T start (edge-rag stopped: $(systemctl --user is-active edge-rag-model.service))" >> logs/queue_fd.log
for tl in heldout heavy duty; do
  for m in deit_tiny efficientnet_lite0 mobilenetv3_small yolo11n yolo11n_seg yolov8n; do
    [ "$(cat $GOV)" = performance ] || { date "+%F %T governor changed: $(cat $GOV), stop" >> logs/queue_fd.log; exit 2; }
    date "+%F %T $tl $m $(bash clocks.sh)" >> logs/queue_fd.log
    python scenario_fixeddesign.py --timeline $tl --model $m --skip-existing >> logs/fd_${tl}_${m}.log 2>&1
    echo "exit $?" >> logs/queue_fd.log
    left=$(ps -eo pid=,args= | awk '$3 ~ /^cotenant/ {print $1}')
    [ -n "$left" ] && { echo "killed leftover co-tenants $left" >> logs/queue_fd.log; kill $left; sleep 5; }
  done
done
date "+%F %T done" >> logs/queue_fd.log
touch QUEUE_FD_DONE
