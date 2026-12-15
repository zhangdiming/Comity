import argparse, json, os
import numpy as np
import controllers as C
from run import run, SLO
from scenario import COND, charac, parse, saturation, cooldown
from scenario_r4 import charac2, polite_choice, profile2, LOADS
from edgert import spec_of

LAT_H = {"lat_h1": dict(gpulat="yolo11n_seg_fp16:30"), "lat_h2": dict(gpulat="efficientnet_lite0_fp16:100")}
TIMELINE_H = [dict(dur=15, load=0.35), dict(dur=15, load=0.6, lat="lat_h1"), dict(dur=15, load=0.6, gpu=1),
              dict(dur=15, load=0.6, lat="lat_h1"), dict(dur=15, load=0.35, cpu=4), dict(dur=15, load=0.8, lat="lat_h2"),
              dict(dur=15, load=0.35, lat="lat_h1"), dict(dur=15, load=0.35, cpu=4, gpu=1),
              dict(dur=15, load=0.6, lat="lat_h2"), dict(dur=15, load=0.6)]


def cells_all(model):

    rows, alone, cells = charac2(model)
    for l in open(f"results/charac4_{model}.jsonl"):
        r = json.loads(l)
        if r["cfg"] == "alone": alone[r["cond"]] = r
        else: cells[(r["cond"], r["load"])][r["cfg"]] = r
    return rows, alone, cells


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--runtimes", default="async-best,oracle-polite,gradient2,edgeadart,edgeadart-typed,edgeadart-typed-pf")
    ap.add_argument("--seeds", default="6,7,8,9,10"); ap.add_argument("--tdir", default="traces_heldout")
    ap.add_argument("--cool-to", type=float, default=58.0); ap.add_argument("--cool-max", type=float, default=150.0)
    a = ap.parse_args()
    rows1, cells1 = charac(a.model); sat = saturation(rows1)
    rows2, alone, cells = cells_all(a.model)
    phases = [dict(dur=p["dur"], rate=round(p["load"] * sat, 1), **{k: p[k] for k in ("cpu", "gpu", "lat") if k in p})
              | LAT_H.get(p.get("lat"), {}) for p in TIMELINE_H]
    nominal = min(set.intersection(*[set(cells1[k]) for k in cells1 if k[0] == "nominal"]),
                  key=lambda c: (np.mean([cells1[k][c]["miss"] for k in cells1 if k[0] == "nominal"]),
                                 np.mean([cells1[k][c]["p95"] or 1e9 for k in cells1 if k[0] == "nominal"])))
    pc = [(cond, cells[(cond, min(LOADS, key=lambda x: abs(x - tl["load"])))])
          for tl in TIMELINE_H for cond in [tl.get("lat") or COND(tl)]]
    polite = [polite_choice(c, alone, cond) for cond, c in pc]
    common = set.intersection(*[set(c) for _, c in pc])
    best_fixed = min(common, key=lambda k: (np.mean([c[k]["miss"] for _, c in pc]), np.mean([c[k]["p95"] or 1e9 for _, c in pc])))
    prof = profile2(rows2, sat); slo = SLO[spec_of(a.model)["task"]]; g = {p: prof[p]["g"] for p in prof}
    print("phases", phases); print("nominal", nominal, "hindsight", best_fixed); print("polite", polite, flush=True)
    os.makedirs(a.tdir, exist_ok=True)

    class A: pass
    rts = a.runtimes.split(",")
    for seed in map(int, a.seeds.split(",")):
        for rt in rts[seed % len(rts):] + rts[:seed % len(rts)]:
            t_cool, tj0 = cooldown(a.cool_to, a.cool_max)
            args = A(); args.model = a.model; args.slo = None; args.ctl_period = 0.25; args.max_workers = 5
            args.max_depth = 6; args.gpu_stressor = "yolov8n_fp32"; args.runtime = "pipeline"; args.stress_script = "cotenant.py"
            ctl = {"async-best": lambda: C.Fixed(parse(best_fixed)),
                   "oracle-polite": lambda: C.PhaseOracle([parse(k) for k in polite]),
                   "gradient2": lambda: C.Gradient2(parse(nominal).placement),
                   "edgeadart": lambda: C.ProfilePolite({k: v for k, v in cells.items() if k[0] in C.COND.values()},
                                                        sat, g, slo),
                   "edgeadart-typed": lambda: C.ProfilePoliteTyped({k: v for k, v in cells.items()
                                                                     if k[0] in C.ProfilePoliteTyped.cond.values()},
                                                                    sat, g, slo),
                   "edgeadart-typed-pf": lambda: C.ProfilePoliteTypedPF({k: v for k, v in cells.items()
                                                                          if k[0] in C.ProfilePoliteTyped.cond.values()},
                                                                         sat, g, slo)}[rt]()
            out = f"{a.tdir}/{a.model}_{rt}_s{seed}.json.gz"
            tr = run(args, phases, ctl, out, seed=seed, extra=dict(cooldown_s=t_cool, tj_start=tj0, alone=alone))
            allr = tr["records"]; miss = np.mean([r["dropped"] or r["lat"] > tr["slo"] for r in allr])
            p99 = {}
            for pi, v in tr["ct_lat"].items():
                lat = np.array([np.nan if x is None else x for x in v["lat_ms"]])
                if np.isfinite(lat).any(): p99[phases[int(pi)]["lat"] + f"@{pi}"] = round(float(np.nanpercentile(lat, 99)), 2)
            t0 = tr["bounds"][1][1]; tel = [s for s in tr["telemetry"] if s["t"] >= t0]
            print(json.dumps(dict(model=a.model, rt=rt, seed=seed, miss=round(float(miss), 4), lat_p99=p99,
                                  power=round(float(np.mean([s["power_w"] for s in tel])), 2), switches=tr["switches"])),
                  flush=True)
