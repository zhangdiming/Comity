import argparse, json, time
import numpy as np
import cotenant
from edgert import Engine, Pipeline, Config, spec_of, PLACEMENTS
from telemetry import Telemetry
from run import Stressors, load_images, SLO
from charac import measure
from charac2 import FIELDS
from scenario import charac, saturation


def lat_stats(lat, period):
    ok = lat[~np.isnan(lat)] * 1e3
    if len(ok) == 0: return dict(ct_n=int(len(lat)))
    return dict(ct_n=int(len(lat)), ct_p50=float(np.percentile(ok, 50)), ct_p95=float(np.percentile(ok, 95)),
                ct_p99=float(np.percentile(ok, 99)), ct_mean=float(ok.mean()),
                ct_miss=float((np.isnan(lat) | (np.nan_to_num(lat, nan=1e9) > period)).mean()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--dur", type=float, default=5.0)
    ap.add_argument("--gpulat", default="yolov8n_fp16:60"); ap.add_argument("--cpulat", default="100:16")
    ap.add_argument("--conditions", default="lat_gpu,lat_cpu"); ap.add_argument("--loads", default="0.35,0.6,0.8")
    ap.add_argument("--workers", default="1,3,5"); ap.add_argument("--depths", default="1,2,4,6")
    ap.add_argument("--labels", default=None, help="condition names written to the output (default: --conditions)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    label = dict(zip(a.conditions.split(","), (a.labels or a.conditions).split(",")))
    conds = {"lat_gpu": (dict(gpulat=a.gpulat), "gpu", 1 / float(a.gpulat.split(":")[1])),
             "lat_cpu": (dict(cpulat=a.cpulat), "cpu", 1 / float(a.cpulat.split(":")[0]))}
    spec = spec_of(a.model); eng = Engine(f"models/{a.model}_fp16.engine"); imgs, _ = load_images(spec["task"])
    slo = SLO[spec["task"]]; sat = saturation(charac(a.model)[0])
    pipe = Pipeline(eng, spec, Config("cpu", 1, 2)); tel = Telemetry().start()
    stress = Stressors(script="cotenant.py"); rng = np.random.default_rng(0)
    grid = [Config(p, k, d) for p in PLACEMENTS for k in map(int, a.workers.split(",")) for d in map(int, a.depths.split(","))
            if pipe.admissible(Config(p, k, d))[0]]
    with open(a.out or f"results/charac3_{a.model}.jsonl", "a") as f:
        for cond in a.conditions.split(","):
            kw, kind, period = conds[cond]
            stress.set(**kw); time.sleep(8.0)
            t0 = time.perf_counter(); time.sleep(2 * a.dur); w = tel.window(2 * a.dur)
            alone = lat_stats(cotenant.read_lat(kind, t0, t0 + 2 * a.dur), period)
            if alone["ct_n"] < 0.8 * 2 * a.dur / period:
                raise RuntimeError(f"{cond}: co-tenant logged {alone['ct_n']} releases in {2 * a.dur} s")
            f.write(json.dumps(dict(model=a.model, cond=label[cond], cfg="alone", sat=sat, period_ms=period * 1e3,
                                    **alone, **{k: w.get(k) for k in FIELDS})) + "\n")
            print(label[cond], "alone", alone, flush=True)
            for load in map(float, a.loads.split(",")):
                rate = round(load * sat, 1)
                for cfg in grid:
                    pipe.set_config(cfg)
                    measure(pipe, imgs, rate, slo, 1.0, tel, rng)
                    t0 = time.perf_counter(); m = measure(pipe, imgs, rate, slo, a.dur, tel, rng); w = tel.window(a.dur)
                    m.update({k: w.get(k) for k in FIELDS}); m.update(lat_stats(cotenant.read_lat(kind, t0, t0 + a.dur), period))
                    f.write(json.dumps(dict(model=a.model, cond=label[cond], load=load, rate=rate, sat=sat, period_ms=period * 1e3,
                                            cfg=cfg.key(), placement=cfg.placement, workers=cfg.workers, depth=cfg.depth,
                                            **m)) + "\n"); f.flush()
                    print(label[cond], rate, cfg.key(), "miss %.3f p95 %s | ct p50 %s p99 %s miss %s" % (
                        m["miss"], m["p95"] and round(m["p95"], 1), m.get("ct_p50") and round(m["ct_p50"], 1),
                        m.get("ct_p99") and round(m["ct_p99"], 1), m.get("ct_miss") and round(m["ct_miss"], 3)), flush=True)
            stress.set()
    stress.stop(); tel.stop(); pipe.stop()
