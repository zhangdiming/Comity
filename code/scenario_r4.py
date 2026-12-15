import argparse, collections, json, os
import numpy as np
from edgert import Config
import controllers as C
from run import run, SLO
from scenario import TIMELINE, COND, charac, parse, saturation, profile_from, cooldown, nearest_cell
from edgert import spec_of

LOADS = (0.35, 0.6, 0.8)
LAT = {"lat_gpu": dict(gpulat="yolov8n_fp16:60"), "lat_cpu": dict(cpulat="100:16")}
TIMELINE_R4 = [dict(p) for p in TIMELINE]
TIMELINE_R4[6] = dict(dur=15, load=0.6, lat="lat_gpu")
TIMELINE_R4[8] = dict(dur=15, load=0.35, lat="lat_cpu")


def cond_of(ph):
    return "lat_gpu" if ph.get("gpulat") else "lat_cpu" if ph.get("cpulat") else COND(ph)


def charac2(model):

    rows = [json.loads(l) for f in (f"results/charac2_{model}.jsonl", f"results/charac3_{model}.jsonl")
            if os.path.exists(f) for l in open(f)]
    alone = {r["cond"]: r for r in rows if r["cfg"] == "alone"}
    cells = collections.defaultdict(dict)
    for r in rows:
        if r["cfg"] != "alone": cells[(r["cond"], r["load"])][r["cfg"]] = r
    return rows, alone, cells


def ct_score(r, alone, cond):

    if cond.startswith("lat"): return -r["ct_p99"] if r.get("ct_p99") is not None else -1e9
    xs = [r[f"ct_{k}_rate"] / alone[cond][f"ct_{k}_rate"] for k in ("cpu", "gpu")
          if alone.get(cond, {}).get(f"ct_{k}_rate")]
    return float(np.mean(xs)) if xs else -(r["power_w"] or 0) / max(r["thr"], 1e-6)


def cell_for(cells, phase, load):
    cond = cond_of(phase); cond = "nominal" if cond == "mem3" else cond
    return cond, cells[(cond, min(LOADS, key=lambda x: abs(x - load)))]


def polite_choice(cell, alone, cond, tol=0.005):
    best_miss = min(r["miss"] for r in cell.values())
    ok = [r for r in cell.values() if r["miss"] <= best_miss + tol]
    return max(ok, key=lambda r: (ct_score(r, alone, cond), -r["workers"], -r["depth"]))["cfg"]


def profile2(rows, sat):

    prof = {}
    nom = [r for r in rows if r.get("cond") == "nominal" and r["cfg"] != "alone" and r.get("w")]
    for p in sorted({r["placement"] for r in nom}):
        rs = [r for r in nom if r["placement"] == p]
        lo = [r for r in rs if r["load"] == min(LOADS) and r["workers"] >= 3 and r["depth"] >= 4] or rs
        med = lambda f: float(np.median([f(r) for r in lo]))
        good = [r["thr"] for r in rs if r["miss"] < 0.05]
        prof[p] = dict(w=med(lambda r: r["w"]), l=med(lambda r: r["l"]),
                       c=med(lambda r: r["cpu_own"] / max(r["thr"], 1e-6)),
                       g=med(lambda r: r["gpu_load"] / max(r["thr"], 1e-6)),
                       e=med(lambda r: r["power_w"] / max(r["thr"], 1e-6) * 1e3),
                       mu=float(max(good) * 1.1) if good else float(sat))
    return prof


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--runtimes", default="async-nom,async-best,oracle-greedy,oracle-polite,gradient2,edgeadart-greedy,edgeadart")
    ap.add_argument("--seeds", default="1,2,3,4,5"); ap.add_argument("--tdir", default="traces_r4")
    ap.add_argument("--cool-to", type=float, default=58.0); ap.add_argument("--cool-max", type=float, default=150.0)
    a = ap.parse_args()
    rows1, cells1 = charac(a.model); sat = saturation(rows1)
    rows2, alone, cells2 = charac2(a.model)
    phases = [dict(dur=p["dur"], rate=round(p["load"] * sat, 1), **{k: p[k] for k in ("cpu", "gpu", "mem") if k in p})
              | LAT.get(p.get("lat"), {}) for p in TIMELINE_R4]

    nominal = min(set.intersection(*[set(cells1[k]) for k in cells1 if k[0] == "nominal"]),
                  key=lambda c: (np.mean([cells1[k][c]["miss"] for k in cells1 if k[0] == "nominal"]),
                                 np.mean([cells1[k][c]["p95"] or 1e9 for k in cells1 if k[0] == "nominal"])))
    pc = [cell_for(cells2, p, tl["load"]) for p, tl in zip(phases, TIMELINE_R4)]
    greedy = [min(c.values(), key=lambda r: (round(r["miss"], 3), r["p95"] or 1e9))["cfg"] for _, c in pc]
    polite = [polite_choice(c, alone, cond) for cond, c in pc]
    common = set.intersection(*[set(c) for _, c in pc])
    best_fixed = min(common, key=lambda k: (np.mean([c[k]["miss"] for _, c in pc]), np.mean([c[k]["p95"] or 1e9 for _, c in pc])))
    prof = profile2(rows2, sat); slo = SLO[spec_of(a.model)["task"]]
    print("phases", phases); print("nominal", nominal, "hindsight", best_fixed); print("greedy", greedy); print("polite", polite)
    print("profile", json.dumps(prof), flush=True)
    os.makedirs(a.tdir, exist_ok=True)

    class A: pass
    rts = a.runtimes.split(",")
    for seed in map(int, a.seeds.split(",")):
        for rt in rts[seed % len(rts):] + rts[:seed % len(rts)]:
            t_cool, tj0 = cooldown(a.cool_to, a.cool_max)
            args = A(); args.model = a.model; args.slo = None; args.ctl_period = 0.25; args.max_workers = 5
            args.max_depth = 6; args.gpu_stressor = "yolov8n_fp32"; args.runtime = "pipeline"; args.stress_script = "cotenant.py"
            ctl = {"async-nom": lambda: C.Fixed(parse(nominal)), "async-best": lambda: C.Fixed(parse(best_fixed)),
                   "oracle-greedy": lambda: C.PhaseOracle([parse(k) for k in greedy]),
                   "oracle-polite": lambda: C.PhaseOracle([parse(k) for k in polite]),
                   "gradient2": lambda: C.Gradient2(parse(nominal).placement),
                   "edgeadart-greedy": lambda: C.EdgeAdaRT(profile_from(rows1, sat), slot_term=True),
                   "edgeadart": lambda: C.ProfilePolite({k: v for k, v in cells2.items() if k[0] in C.COND.values()}, sat,
                                                        {p: prof[p]["g"] for p in prof}, slo),
                   "edgeadart-typed": lambda: C.ProfilePoliteTyped({k: v for k, v in cells2.items()
                                                                     if k[0] in C.ProfilePoliteTyped.cond.values()}, sat,
                                                                    {p: prof[p]["g"] for p in prof}, slo),
                   "edgeadart-typed-pf": lambda: C.ProfilePoliteTypedPF({k: v for k, v in cells2.items()
                                                                          if k[0] in C.ProfilePoliteTyped.cond.values()},
                                                                         sat, {p: prof[p]["g"] for p in prof}, slo),
                   "edgeadart-model": lambda: C.PoliteEdgeAdaRT(prof, slo)}[rt]()
            out = f"{a.tdir}/{a.model}_{rt}_s{seed}.json.gz"
            tr = run(args, phases, ctl, out, seed=seed, extra=dict(cooldown_s=t_cool, tj_start=tj0, alone=alone))
            allr = tr["records"]; miss = np.mean([r["dropped"] or r["lat"] > tr["slo"] for r in allr])
            ok = [r["lat"] for r in allr if not r["dropped"]]
            t0 = tr["bounds"][1][1]; tel = [s for s in tr["telemetry"] if s["t"] >= t0]
            ctg = [s["ct_gpu_rate"] for s in tel if s.get("ct_gpu_rate")]; ctc = [s["ct_cpu_rate"] for s in tel if s.get("ct_cpu_rate")]
            lat = {v["kind"]: np.array([np.nan if x is None else x for x in v["lat_ms"]]) for v in tr["ct_lat"].values()}
            p99 = {k: round(float(np.nanpercentile(v, 99)), 2) for k, v in lat.items() if np.isfinite(v).any()}
            print(json.dumps(dict(model=a.model, rt=rt, seed=seed, miss=round(float(miss), 4),
                                  p95=round(float(np.percentile(ok, 95) * 1e3), 1),
                                  ct_gpu=round(float(np.mean(ctg)), 1) if ctg else None,
                                  ct_cpu=round(float(np.mean(ctc)), 1) if ctc else None,
                                  lat_p99=p99, power=round(float(np.mean([s["power_w"] for s in tel])), 2),
                                  switches=tr["switches"])), flush=True)
