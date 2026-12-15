import json, sys, time
from telemetry import Telemetry
from scenario_duty import DutyStressors

if __name__ == "__main__":
    tel = Telemetry().start(); stress = DutyStressors(script="cotenant.py"); time.sleep(3.0)
    base = tel.window(2.0).get("gpu_load")
    for c in ["full"] + sys.argv[1:]:
        stress.set(gpu=1 if c == "full" else c); time.sleep(8.0)
        time.sleep(10.0); w = tel.window(10.0)
        print(json.dumps(dict(cand=c, idle_gpu_load=base, gpu_load=w.get("gpu_load"), ct_gpu_rate=w.get("ct_gpu_rate"),
                              power_w=w.get("power_w"))), flush=True)
        stress.set(); time.sleep(3.0)
    stress.stop(); tel.stop()
