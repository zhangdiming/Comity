import argparse, json, time
import numpy as np
from edgert import Engine, Pipeline, Config, spec_of, PLACEMENTS
from telemetry import Telemetry
from run import load_images, SLO
from charac import measure
from charac2 import FIELDS
from scenario import charac, saturation
from scenario_duty import DutyStressors, BE_X

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--dur", type=float, default=4.0)
    ap.add_argument("--conditions", default="be_lo,be_hi"); ap.add_argument("--loads", default="0.35,0.6")
    ap.add_argument("--workers", default="1,3,5"); ap.add_argument("--depths", default="1,2,4,6")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    spec = spec_of(a.model); eng = Engine(f"models/{a.model}_fp16.engine"); imgs, _ = load_images(spec["task"])
    slo = SLO[spec["task"]]; sat = saturation(charac(a.model)[0])
    pipe = Pipeline(eng, spec, Config("cpu", 1, 2)); tel = Telemetry().start()
    stress = DutyStressors(script="cotenant.py"); rng = np.random.default_rng(0)
    grid = [Config(p, k, d) for p in PLACEMENTS for k in map(int, a.workers.split(",")) for d in map(int, a.depths.split(","))
            if pipe.admissible(Config(p, k, d))[0]]
    with open(a.out or f"results/charac6_{a.model}.jsonl", "a") as f:
        for cond in a.conditions.split(","):
            stress.set(gpu=BE_X[cond]); time.sleep(6.0)
            time.sleep(2 * a.dur); w = tel.window(2 * a.dur)
            if not w.get("ct_gpu_rate"): raise RuntimeError(f"{cond}: co-tenant published no throughput")
            f.write(json.dumps(dict(model=a.model, cond=cond, cfg="alone", sat=sat, duty=BE_X[cond],
                                    **{k: w.get(k) for k in FIELDS})) + "\n")
            print(cond, "alone gpu_load %.3f ct_gpu %.1f" % (w.get("gpu_load"), w.get("ct_gpu_rate")), flush=True)
            for load in map(float, a.loads.split(",")):
                rate = round(load * sat, 1)
                for cfg in grid:
                    pipe.set_config(cfg)
                    measure(pipe, imgs, rate, slo, 1.0, tel, rng)
                    m = measure(pipe, imgs, rate, slo, a.dur, tel, rng); w = tel.window(a.dur)
                    m.update({k: w.get(k) for k in FIELDS})
                    f.write(json.dumps(dict(model=a.model, cond=cond, load=load, rate=rate, sat=sat, cfg=cfg.key(),
                                            placement=cfg.placement, workers=cfg.workers, depth=cfg.depth, **m)) + "\n"); f.flush()
                    print(cond, rate, cfg.key(), "miss %.3f p95 %s ct_gpu %s gpu_load %.2f" % (
                        m["miss"], m["p95"] and round(m["p95"], 1), m["ct_gpu_rate"] and round(m["ct_gpu_rate"], 1),
                        m["gpu_load"] or 0), flush=True)
            stress.set()
    stress.stop(); tel.stop(); pipe.stop()
