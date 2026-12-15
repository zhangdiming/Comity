import argparse, json, re, subprocess, time
import numpy as np
import cotenant
from edgert import Engine, Pipeline, Config, spec_of, PLACEMENTS
from telemetry import Telemetry
from run import Stressors, load_images, SLO
from charac import measure
from charac2 import FIELDS
from charac3 import lat_stats
from scenario import charac, saturation

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--expect", required=True, help="e.g. 15W")
    ap.add_argument("--loads", default="0.35,0.6"); ap.add_argument("--workers", default="1,3,5")
    ap.add_argument("--depths", default="1,2,4,6"); ap.add_argument("--dur", type=float, default=5.0)
    ap.add_argument("--sat", type=float, default=None); ap.add_argument("--tag", default=None)
    a = ap.parse_args()


    pm = subprocess.run(["nvpmodel", "-q", "--verbose"], capture_output=True, text=True).stdout
    lim = [re.search(r"REAL_VAL: (\S+) CONF_VAL: (\S+)", l).groups() for l in pm.splitlines() if "ARG MAX_FREQ" in l]
    if f"NV Power Mode: {a.expect}" not in pm or not lim or any(int(r) != int(c) for r, c in lim):
        raise SystemExit(f"the limits of {a.expect} are not in force: {lim}")
    spec = spec_of(a.model); eng = Engine(f"models/{a.model}_fp16.engine"); imgs, _ = load_images(spec["task"])
    slo = SLO[spec["task"]]; sat = a.sat or saturation(charac(a.model)[0])
    pipe = Pipeline(eng, spec, Config("cpu", 1, 2)); tel = Telemetry().start()
    stress = Stressors(script="cotenant.py"); rng = np.random.default_rng(0)
    grid = [Config(p, k, d) for p in PLACEMENTS for k in map(int, a.workers.split(",")) for d in map(int, a.depths.split(","))
            if pipe.admissible(Config(p, k, d))[0]]
    conds = {"gpu1": (dict(gpu=1), 3.0, 4.0), "lat_gpu": (dict(gpulat="yolov8n_fp16:60"), 8.0, 2 * a.dur)}
    with open(f"results/charac_pm{a.tag or a.expect}_{a.model}.jsonl", "a") as f:
        for cond, (kw, settle, win) in conds.items():
            stress.set(**kw); time.sleep(settle)
            t0 = time.perf_counter(); time.sleep(win); w = tel.window(win)
            lat = lat_stats(cotenant.read_lat("gpu", t0, t0 + win), 1 / 60) if cond == "lat_gpu" else {}
            f.write(json.dumps(dict(model=a.model, cond=cond, cfg="alone", sat=sat, pm=a.expect, **lat,
                                    **{k: w.get(k) for k in FIELDS})) + "\n")
            for load in map(float, a.loads.split(",")):
                rate = round(load * sat, 1)
                for cfg in grid:
                    pipe.set_config(cfg)
                    measure(pipe, imgs, rate, slo, 1.0, tel, rng)
                    t0 = time.perf_counter(); m = measure(pipe, imgs, rate, slo, a.dur, tel, rng); w = tel.window(a.dur)
                    m.update({k: w.get(k) for k in FIELDS})
                    if cond == "lat_gpu": m.update(lat_stats(cotenant.read_lat("gpu", t0, t0 + a.dur), 1 / 60))
                    f.write(json.dumps(dict(model=a.model, cond=cond, load=load, rate=rate, sat=sat, pm=a.expect, cfg=cfg.key(),
                                            placement=cfg.placement, workers=cfg.workers, depth=cfg.depth, **m)) + "\n"); f.flush()
                    print(cond, rate, cfg.key(), "miss %.3f ct_gpu %s ct_p99 %s gpu %s MHz" % (
                        m["miss"], m.get("ct_gpu_rate") and round(m["ct_gpu_rate"], 1), m.get("ct_p99") and round(m["ct_p99"], 1),
                        m.get("gpu_mhz")), flush=True)
            stress.set()
    stress.stop(); tel.stop(); pipe.stop()
