#!/bin/bash
cd ~/edgeadart; source ~/edgeadart/env.sh
want="cpu_max 1728000 gpu performance 1020000000 emc_max 3199000000"
[ "$(bash clocks.sh)" = "$want" ] || { echo "clock limits differ: $(bash clocks.sh)"; exit 1; }
pkill -9 -f "python cotenant" ; sleep 1
md5sum controllers.py cotenant.py cotenant_duty.py cotenant_probe.py charac3.py charac6.py mech.py run.py edgert.py \
    scenario.py scenario_r4.py scenario_duty.py > results/md5_queue11b.txt
for m in efficientnet_lite0 yolov8n yolo11n_seg deit_tiny; do
    python charac6.py --model $m > results/charac6_$m.log 2>&1
done
echo CHARAC6DONE
for m in yolo11n mobilenetv3_small efficientnet_lite0 yolov8n yolo11n_seg deit_tiny; do
    python mech.py --model $m > results/mech_$m.log 2>&1
done
echo MECHDONE
python scenario_duty.py --model yolo11n --seeds 99 --runtimes edgeadart-typed,known-kind --tdir traces_duty_smoke \
    > results/smoke16.log 2>&1
echo SMOKE16
until [ -f GO11 ]; do sleep 30; done
for m in $(cat GO11); do
    python scenario_duty.py --model $m >> results/duty_$m.log 2>&1
done
bash clocks.sh
echo QUEUE11DONE
