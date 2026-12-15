import argparse, json, time
import numpy as np
import cotenant
from edgert import Engine, Pipeline, Config, spec_of
from telemetry import Telemetry
from run import Stressors, load_images, SLO
from charac import measure
from charac2 import FIELDS
from scenario import charac, saturation
from charac7 import CONDS, GOV, ct_stats
from analyze_c019 import MODELS

BLOCKS = 6
COND_ORDER = ("be32", "per16")


def parse(key):
    p, w, d = key.split("-"); return Config(p, int(w[1:]), int(d[1:]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--blocks", type=int, default=BLOCKS)
    ap.add_argument("--frozen", default="results/r21b_frozen.json"); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    mi = MODELS.index(a.model); frozen = json.load(open(a.frozen))
    spec = spec_of(a.model); eng = Engine(f"models/{a.model}_fp16.engine"); imgs, _ = load_images(spec["task"])
    slo = SLO[spec["task"]]; sat = saturation(charac(a.model)[0])
    pipe = Pipeline(eng, spec, Config("cpu", 1, 2)); tel = Telemetry().start()
    cotenant.clear(); rng = np.random.default_rng(300 + mi)
    with open(a.out or f"results/r21b_frozen_{a.model}.jsonl", "a") as f:
        for block in range(a.blocks):
            conds = COND_ORDER if (block + mi) % 2 == 0 else COND_ORDER[::-1]
            for pos, cond in enumerate(conds):
                cells = frozen.get(cond, {}).get(a.model, {})
                if not cells: continue
                c = CONDS[cond]; dur = c["dur"]; orng = np.random.default_rng([21, mi, block, COND_ORDER.index(cond)])
                if c["kind"] == "be":
                    stress = Stressors(gpu_model=c["engine"], script="betenant_log.py"); stress.set(gpu=1)
                else:
                    stress = Stressors(script="cotenant.py"); stress.set(gpulat=c["spec"])
                try:
                    time.sleep(8.0)
                    t0 = time.perf_counter(); time.sleep(2 * dur); w = tel.window(2 * dur); alone = ct_stats(c, t0, 2 * dur)
                    if c["kind"] == "be" and (not w.get("ct_gpu_rate") or alone["bejob_n"] < 50):
                        raise RuntimeError(f"{cond} block {block}: co-tenant published no throughput or job log ({alone})")
                    if c["kind"] == "per" and alone["ct_n"] < 0.8 * 2 * dur * float(c["spec"].split(":")[1]):
                        raise RuntimeError(f"{cond} block {block}: co-tenant logged {alone['ct_n']} releases in {2 * dur} s")
                    meta = dict(block=block, position=pos, governor=open(GOV).read().strip(), co_tenant=c.get("engine") or c["spec"])
                    f.write(json.dumps(dict(model=a.model, cond=cond, cfg="alone", sat=sat, **meta, **alone,
                                            **{k: w.get(k) for k in FIELDS})) + "\n"); f.flush()
                    print(block, cond, "alone", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in alone.items()},
                          "ct_gpu %s gpu_load %.2f" % (w.get("ct_gpu_rate") and round(w["ct_gpu_rate"], 1), w.get("gpu_load") or 0),
                          flush=True)
                    loads = sorted(cells); loads = [loads[i] for i in orng.permutation(len(loads))]
                    k = 0
                    for load in loads:
                        sel = cells[load]; keys = sorted({s[p] for s in sel.values() for p in ("gpur", "gpud")})
                        keys = [keys[i] for i in orng.permutation(len(keys))]
                        rate = round(float(load) * sat, 1)
                        for key in keys:
                            cfg = parse(key); pipe.set_config(cfg)
                            measure(pipe, imgs, rate, slo, 1.0, tel, rng)
                            t0 = time.perf_counter(); m = measure(pipe, imgs, rate, slo, dur, tel, rng); w = tel.window(dur)
                            m.update({q: w.get(q) for q in FIELDS}); m.update(ct_stats(c, t0, dur))
                            role = {s: p for s, v in sel.items() for p in ("gpur", "gpud") if v[p] == key}
                            f.write(json.dumps(dict(model=a.model, cond=cond, block=block, position=pos, order=k,
                                                    load=float(load), rate=rate, sat=sat, cfg=key, placement=cfg.placement,
                                                    workers=cfg.workers, depth=cfg.depth, sets=role, **m)) + "\n")
                            f.flush(); k += 1
                            print(block, cond, rate, key, role, "miss %.3f | ct_gpu %s job p99 %s | ct p99 %s" % (
                                m["miss"], m.get("ct_gpu_rate") and round(m["ct_gpu_rate"], 1),
                                m.get("bejob_p99") and round(m["bejob_p99"], 2), m.get("ct_p99") and round(m["ct_p99"], 2)),
                                flush=True)
                finally:
                    stress.stop(); cotenant.clear(); time.sleep(2.0)
    tel.stop(); pipe.stop()
