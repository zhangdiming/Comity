import argparse, json, time
import numpy as np
import cotenant
from edgert import Engine, Pipeline, Config, spec_of, PLACEMENTS
from telemetry import Telemetry
from run import Stressors, load_images, SLO
from charac import measure
from charac2 import FIELDS
from charac3 import lat_stats
from scenario import charac, saturation

CONDS = {"be32": dict(kind="be", engine="yolov8n_fp32", dur=4.0),
         "be16": dict(kind="be", engine="yolov8n_fp16", dur=4.0),
         "per16": dict(kind="per", spec="yolov8n_fp16:60", dur=5.0),
         "per32": dict(kind="per", spec="yolov8n_fp32:30", dur=5.0)}
ORDER = ["be32", "be16", "per16", "per32"]
GOV = "/sys/devices/platform/17000000.gpu/devfreq_dev/governor"


def job_stats(x):

    x = x[~np.isnan(x)] * 1e3
    if len(x) == 0: return dict(bejob_n=0)
    return dict(bejob_n=int(len(x)), bejob_p50=float(np.percentile(x, 50)), bejob_p95=float(np.percentile(x, 95)),
                bejob_p99=float(np.percentile(x, 99)), bejob_mean=float(x.mean()))


def ct_stats(c, t0, dur):
    if c["kind"] == "be": return job_stats(cotenant.read_lat("gpube", t0, t0 + dur))
    period = 1 / float(c["spec"].split(":")[1])
    return lat_stats(cotenant.read_lat("gpu", t0, t0 + dur), period)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--rot", type=int, default=0)
    ap.add_argument("--conditions", default=None, help="comma list; default: ORDER rotated by --rot")
    ap.add_argument("--loads", default="0.35,0.6,0.8")
    ap.add_argument("--workers", default="1,3,5"); ap.add_argument("--depths", default="1,2,4,6")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    conds = a.conditions.split(",") if a.conditions else ORDER[a.rot % 4:] + ORDER[:a.rot % 4]
    spec = spec_of(a.model); eng = Engine(f"models/{a.model}_fp16.engine"); imgs, _ = load_images(spec["task"])
    slo = SLO[spec["task"]]; sat = saturation(charac(a.model)[0])
    pipe = Pipeline(eng, spec, Config("cpu", 1, 2)); tel = Telemetry().start()
    cotenant.clear(); rng = np.random.default_rng(0)
    grid = [Config(p, k, d) for p in PLACEMENTS for k in map(int, a.workers.split(",")) for d in map(int, a.depths.split(","))
            if pipe.admissible(Config(p, k, d))[0]]
    with open(a.out or f"results/charac7_{a.model}.jsonl", "a") as f:
        for pos, cond in enumerate(conds):
            c = CONDS[cond]; dur = c["dur"]
            if c["kind"] == "be":
                stress = Stressors(gpu_model=c["engine"], script="betenant_log.py"); stress.set(gpu=1)
            else:
                stress = Stressors(script="cotenant.py"); stress.set(gpulat=c["spec"])
            time.sleep(8.0)
            t0 = time.perf_counter(); time.sleep(2 * dur); w = tel.window(2 * dur); alone = ct_stats(c, t0, 2 * dur)
            if c["kind"] == "be" and (not w.get("ct_gpu_rate") or alone["bejob_n"] < 50):
                raise RuntimeError(f"{cond}: co-tenant published no throughput or job log ({alone})")
            if c["kind"] == "per" and alone["ct_n"] < 0.8 * 2 * dur * float(c["spec"].split(":")[1]):
                raise RuntimeError(f"{cond}: co-tenant logged {alone['ct_n']} releases in {2 * dur} s")
            meta = dict(position=pos, governor=open(GOV).read().strip(), co_tenant=c.get("engine") or c["spec"])
            f.write(json.dumps(dict(model=a.model, cond=cond, cfg="alone", sat=sat, **meta, **alone,
                                    **{k: w.get(k) for k in FIELDS})) + "\n"); f.flush()
            print(cond, "alone", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in alone.items()},
                  "ct_gpu %s gpu_load %.2f" % (w.get("ct_gpu_rate") and round(w["ct_gpu_rate"], 1), w.get("gpu_load") or 0),
                  flush=True)
            for load in map(float, a.loads.split(",")):
                rate = round(load * sat, 1)
                for cfg in grid:
                    pipe.set_config(cfg)
                    measure(pipe, imgs, rate, slo, 1.0, tel, rng)
                    t0 = time.perf_counter(); m = measure(pipe, imgs, rate, slo, dur, tel, rng); w = tel.window(dur)
                    m.update({k: w.get(k) for k in FIELDS}); m.update(ct_stats(c, t0, dur))
                    f.write(json.dumps(dict(model=a.model, cond=cond, load=load, rate=rate, sat=sat, cfg=cfg.key(),
                                            placement=cfg.placement, workers=cfg.workers, depth=cfg.depth, **m)) + "\n")
                    f.flush()
                    print(cond, rate, cfg.key(), "miss %.3f | ct_gpu %s job p99 %s | ct p99 %s" % (
                        m["miss"], m.get("ct_gpu_rate") and round(m["ct_gpu_rate"], 1),
                        m.get("bejob_p99") and round(m["bejob_p99"], 2), m.get("ct_p99") and round(m["ct_p99"], 2)),
                        flush=True)
            stress.stop(); cotenant.clear()
    tel.stop(); pipe.stop()
