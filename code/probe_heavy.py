import json, sys, time
import cotenant
from run import Stressors
from telemetry import Telemetry
from charac3 import lat_stats

if __name__ == "__main__":
    tel = Telemetry().start(); stress = Stressors(script="cotenant.py"); time.sleep(3.0)
    base = tel.window(2.0).get("gpu_load")
    for c in sys.argv[1:]:
        hz = float(c.split(":")[1]); stress.set(gpulat=c); time.sleep(8.0)
        t0 = time.perf_counter(); time.sleep(10.0); w = tel.window(10.0)
        s = lat_stats(cotenant.read_lat("gpu", t0, t0 + 10.0), 1 / hz)
        print(json.dumps(dict(cand=c, idle_gpu_load=base, gpu_load=w.get("gpu_load"), power_w=w.get("power_w"), **s)), flush=True)
        stress.set(); time.sleep(3.0)
    stress.stop(); tel.stop()
