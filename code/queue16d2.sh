#!/bin/bash
cd ~/edgeadart; source ~/edgeadart/env.sh
want="cpu_max 1728000 gpu performance 1020000000 emc_max 3199000000"
[ "$(bash clocks.sh)" = "$want" ] || { echo "clocks not MAXN: $(bash clocks.sh)"; exit 1; }
echo "MAXN clocks seen $(date '+%F %T %Z')"
md5sum cotenant_lead.py controllers_yield3.py scenario_lead.py analyze_lead.py queue16d2.sh > results/md5_queue16d2.txt
mv results/lead_dev_mobilenetv3_small.log results/lead_dev_mobilenetv3_small_crashed.log
python scenario_lead.py --model mobilenetv3_small --dev --seeds 93 --runtimes announced2-yield-lead --tdir traces_lead_dev \
    > results/lead_dev_mobilenetv3_small_rerun.log 2>&1
bash clocks.sh
echo Q16D2DONE
