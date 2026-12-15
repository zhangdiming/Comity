#!/bin/bash
cd ~/edgeadart || exit 1
source ~/miniconda3/etc/profile.d/conda.sh && conda activate edgeadart
mkdir -p logs
G=/sys/devices/platform/17000000.gpu/devfreq_dev/governor
date "+%F %T waiting for governor performance and MAXN_SUPER" >> logs/queue_alone.log
until [ "$(cat $G)" = performance ] && nvpmodel -q 2>/dev/null | grep -q MAXN_SUPER; do sleep 20; done
restore() { systemctl --user start edge-rag-model.service edge-rag-web.service; date "+%F %T restored edge-rag ($(systemctl --user is-active edge-rag-model.service))" >> logs/queue_alone.log; }
trap restore EXIT
systemctl --user stop edge-rag-web.service edge-rag-model.service
date "+%F %T start (governor $(cat $G), edge-rag $(systemctl --user is-active edge-rag-model.service), sunone-web $(systemctl --user is-active sunone-web.service))" >> logs/queue_alone.log
ps -eo pid,args | grep -E "cotenant(_duty)?\.py" | grep -v grep >> logs/queue_alone.log
sleep 60
python remeasure_alone.py --reps 2 > logs/remeasure_alone.log 2>&1
echo "$(date '+%F %T') remeasure_alone.py exit $?" >> logs/queue_alone.log
