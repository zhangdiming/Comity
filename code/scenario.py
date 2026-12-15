import argparse, json, os, collections
import numpy as np
from edgert import Config, spec_of
import controllers as C
from run import run, summarize


TIMELINE = [
    dict(dur=15, load=0.25), dict(dur=15, load=0.6), dict(dur=15, load=0.6, cpu=4), dict(dur=15, load=0.35, cpu=4),
    dict(dur=15, load=0.6, gpu=1), dict(dur=15, load=0.35, cpu=4, gpu=1), dict(dur=15, load=0.6, mem=3),
    dict(dur=15, load=0.8), dict(dur=15, load=0.25, cpu=4), dict(dur=15, load=0.6),
]
COND = lambda ph: "".join(f"{k}{ph[k]}" for k in ("cpu", "gpu", "mem") if ph.get(k)) or "nominal"


def charac(model):
    rows = [json.loads(l) for l in open(f"results/charac_{model}.jsonl")]
    cells = collections.defaultdict(dict)
    for r in rows: cells[(r["cond"], r["rate"])][r["cfg"]] = r
    return rows, cells


def parse(key):
    p, w, d = key.split("-"); return Config(p, int(w[1:]), int(d[1:]))


def score(r):
    return (round(r["miss"], 3), r["p95"] or 1e9)


def nearest_cell(cells, cond, rate):
    rates = sorted({k[1] for k in cells if k[0] == cond})
    rr = min(rates, key=lambda x: abs(x - rate)); return cells[(cond, rr)]


def profile_from(rows, sat):

    prof = {}
    for p in ("cpu", "gpur", "gpud"):
        rs = [r for r in rows if r["cond"] == "nominal" and r["placement"] == p and r["w"]]
        lo = min(r["rate"] for r in rs); lr = [r for r in rs if r["rate"] == lo]
        prof[p] = dict(w=float(np.median([r["w"] for r in lr])), l=float(np.median([r["l"] for r in lr])),
                       mu=float(max(r["thr"] for r in rs if r["miss"] < 0.05) * 1.1))
    return prof


def cooldown(target, cap):

    import time
    from telemetry import _thermal
    p = _thermal("tj-thermal"); t0 = time.time(); rd = lambda: int(open(p).read()) / 1000
    while rd() > target and time.time() - t0 < cap: time.sleep(2)
    return round(time.time() - t0, 1), rd()


def saturation(rows):
    ok = [r for r in rows if r["cond"] == "nominal" and r["miss"] < 0.02]
    return max(r["rate"] for r in ok)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--runtimes", default="static,async-nom,async-best,oracle,edgeadart")
    ap.add_argument("--seeds", default="1,2,3"); ap.add_argument("--profile-model", default=None,
                                                                  help="use another model's characterisation (unseen-model test)")
    ap.add_argument("--sat", type=float, default=None)
    ap.add_argument("--cool-to", type=float, default=58.0); ap.add_argument("--cool-max", type=float, default=150.0)
    a = ap.parse_args()
    rows, cells = charac(a.profile_model or a.model)
    sat = a.sat or saturation(rows)
    phases = [dict(dur=p["dur"], rate=round(p["load"] * sat, 1), **{k: p[k] for k in ("cpu", "gpu", "mem") if k in p})
              for p in TIMELINE]
    nominal = min(set.intersection(*[set(cells[k]) for k in cells if k[0] == "nominal"]),
                  key=lambda c: (np.mean([cells[k][c]["miss"] for k in cells if k[0] == "nominal"]),
                                 np.mean([cells[k][c]["p95"] or 1e9 for k in cells if k[0] == "nominal"])))
    per_phase = [min(nearest_cell(cells, COND(p), p["rate"]).values(), key=score)["cfg"] for p in phases]
    allcfg = set.intersection(*[set(nearest_cell(cells, COND(p), p["rate"])) for p in phases])
    best_fixed = min(allcfg, key=lambda c: (np.mean([nearest_cell(cells, COND(p), p["rate"])[c]["miss"] for p in phases]),
                                            np.mean([nearest_cell(cells, COND(p), p["rate"])[c]["p95"] or 1e9 for p in phases])))
    print("phases", phases); print("nominal-tuned", nominal, "hindsight-best", best_fixed, "oracle", per_phase, flush=True)
    os.makedirs("traces", exist_ok=True)

    class A: pass
    rts = a.runtimes.split(",")
    for seed in map(int, a.seeds.split(",")):


        for rt in rts[seed % len(rts):] + rts[:seed % len(rts)]:
            t_cool, tj0 = cooldown(a.cool_to, a.cool_max)
            args = A(); args.model = a.model; args.slo = None; args.ctl_period = 0.25; args.max_workers = 5
            args.max_depth = 6; args.gpu_stressor = "yolov8n_fp32"; args.runtime = "static" if rt == "static" else "pipeline"
            ctl = {"static": None, "async-nom": C.Fixed(parse(nominal)), "async-best": C.Fixed(parse(best_fixed)),
                   "oracle": C.PhaseOracle([parse(k) for k in per_phase]),
                   "edgeadart": C.EdgeAdaRT(profile_from(rows, sat)) if rt == "edgeadart" else None,
                   "edgeadart2": C.EdgeAdaRT(profile_from(rows, sat), slot_term=True) if rt == "edgeadart2" else None}.get(rt)
            if rt == "learned":
                import learned; ctl = learned.LearnedController(a.model)
            out = f"traces/{a.model}{'_prof-' + a.profile_model if a.profile_model else ''}_{rt}_s{seed}.json.gz"
            tr = run(args, phases, ctl, out, seed=seed, extra=dict(cooldown_s=t_cool, tj_start=tj0))
            s = summarize(tr)
            allr = tr["records"]; miss = np.mean([r["dropped"] or r["lat"] > tr["slo"] for r in allr])
            ok = [r["lat"] for r in allr if not r["dropped"]]
            print(json.dumps(dict(model=a.model, rt=rt, seed=seed, miss=round(float(miss), 4),
                                  p50=round(float(np.percentile(ok, 50) * 1e3), 1), p95=round(float(np.percentile(ok, 95) * 1e3), 1),
                                  p99=round(float(np.percentile(ok, 99) * 1e3), 1),
                                  energy_j=round(float(np.mean([t["power_w"] for t in tr["telemetry"]]) * tr["duration"]), 1),
                                  switches=tr["switches"])), flush=True)
