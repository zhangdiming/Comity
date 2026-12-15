import argparse, json, os, time
import numpy as np
from edgert import Engine, Pipeline, Config, spec_of, PLACEMENTS
from telemetry import Telemetry
from run import Stressors, load_images, SLO
from charac import CONDITIONS, measure
from scenario import charac, saturation

FIELDS = ("power_w", "p_cpu_gpu_cv_w", "p_soc_w", "cpu_own", "cpu_other", "gpu_load", "ct_cpu_rate", "ct_gpu_rate",
          "nvcsw_s", "vcsw_s", "temp_c", "gpu_mhz", "cpu_mhz", "mem_used_mb")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--dur", type=float, default=4.0)
    ap.add_argument("--conditions", default="nominal,gpu1,cpu4,cpu4gpu1"); ap.add_argument("--loads", default="0.35,0.6,0.8")
    ap.add_argument("--workers", default="1,3,5"); ap.add_argument("--depths", default="1,2,4,6")
    a = ap.parse_args()
    spec = spec_of(a.model); eng = Engine(f"models/{a.model}_fp16.engine"); imgs, _ = load_images(spec["task"])
    slo = SLO[spec["task"]]; sat = saturation(charac(a.model)[0])
    pipe = Pipeline(eng, spec, Config("cpu", 1, 2)); tel = Telemetry().start()
    stress = Stressors(script="cotenant.py"); rng = np.random.default_rng(0)
    grid = [Config(p, k, d) for p in PLACEMENTS for k in map(int, a.workers.split(",")) for d in map(int, a.depths.split(","))
            if pipe.admissible(Config(p, k, d))[0]]
    out = f"results/charac2_{a.model}.jsonl"
    with open(out, "a") as f:
        for cond in a.conditions.split(","):
            stress.set(**CONDITIONS[cond]); time.sleep(3.0)
            time.sleep(a.dur); w = tel.window(a.dur)
            f.write(json.dumps(dict(model=a.model, cond=cond, cfg="alone", sat=sat, **{k: w.get(k) for k in FIELDS})) + "\n")
            for load in map(float, a.loads.split(",")):
                rate = round(load * sat, 1)
                for cfg in grid:
                    pipe.set_config(cfg)
                    measure(pipe, imgs, rate, slo, 1.0, tel, rng)
                    m = measure(pipe, imgs, rate, slo, a.dur, tel, rng); w = tel.window(a.dur)
                    m.update({k: w.get(k) for k in FIELDS})
                    rec = dict(model=a.model, cond=cond, load=load, rate=rate, sat=sat, cfg=cfg.key(), placement=cfg.placement,
                               workers=cfg.workers, depth=cfg.depth, **m)
                    f.write(json.dumps(rec) + "\n"); f.flush()
                    print(cond, rate, cfg.key(), "miss %.3f p95 %s ct_gpu %s ct_cpu %s P %.1f" % (
                        m["miss"], m["p95"] and round(m["p95"], 1), m["ct_gpu_rate"] and round(m["ct_gpu_rate"], 1),
                        m["ct_cpu_rate"] and round(m["ct_cpu_rate"], 1), m["power_w"] or 0), flush=True)
    stress.stop(); tel.stop(); pipe.stop()
