import argparse, json, os
import numpy as np
import controllers as C
from run import run, SLO
from scenario import charac, parse, saturation, cooldown
from scenario_r4 import profile2
from edgert import spec_of

SEEDS = {"heldout": "6,7,8,9,10", "heavy": "11,12,13,14,15", "duty": "16,17,18,19,20"}


def setup(timeline, model):

    if timeline == "heldout":
        from scenario_heldout import TIMELINE_H as TL, LAT_H as LAT, cells_all as load
    elif timeline == "heavy":
        from scenario_heavy import TIMELINE_X as TL, LAT_X as LAT, cells_heavy as load
    else:
        from scenario_duty import TIMELINE_D as TL, BE_X, cells_duty as load
    rows1, cells1 = charac(model); sat = saturation(rows1)
    rows2, alone, cells = load(model)
    if timeline == "duty":
        phases = [dict(dur=p["dur"], rate=round(p["load"] * sat, 1), **{k: p[k] for k in ("cpu", "gpu", "be") if k in p})
                  | ({"gpu": BE_X[p["be"]]} if p.get("be") else {}) for p in TL]
        for k, v in BE_X.items(): alone[f"gpu{v}"] = alone[k]
    else:
        phases = [dict(dur=p["dur"], rate=round(p["load"] * sat, 1), **{k: p[k] for k in ("cpu", "gpu", "lat") if k in p})
                  | LAT.get(p.get("lat"), {}) for p in TL]
    return sat, rows2, alone, cells, phases


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeline", required=True, choices=sorted(SEEDS)); ap.add_argument("--model", required=True)
    ap.add_argument("--runtimes", default="fixed-design,edgeadart-typed")
    ap.add_argument("--seeds", default=None); ap.add_argument("--tdir", default=None)
    ap.add_argument("--cool-to", type=float, default=58.0); ap.add_argument("--cool-max", type=float, default=150.0)
    ap.add_argument("--skip-existing", action="store_true", help="resume: skip runs whose trace exists")
    a = ap.parse_args()
    seeds = a.seeds or SEEDS[a.timeline]; tdir = a.tdir or f"traces_fd_{a.timeline}"
    sat, rows2, alone, cells, phases = setup(a.timeline, a.model)
    fixed = json.load(open("results/fixed_design_choice.json"))["models"][a.model]["choice"]
    prof = profile2(rows2, sat); slo = SLO[spec_of(a.model)["task"]]; g = {p: prof[p]["g"] for p in prof}
    design = {k: v for k, v in cells.items() if k[0] in C.ProfilePoliteTyped.cond.values()}
    print("timeline", a.timeline, "phases", phases); print("fixed-design", fixed, flush=True)
    os.makedirs(tdir, exist_ok=True)

    class A: pass
    rts = a.runtimes.split(",")
    for seed in map(int, seeds.split(",")):
        for rt in rts[seed % len(rts):] + rts[:seed % len(rts)]:
            out = f"{tdir}/{a.model}_{rt}_s{seed}.json.gz"
            if a.skip_existing and os.path.exists(out): print("skip", out, flush=True); continue
            t_cool, tj0 = cooldown(a.cool_to, a.cool_max)
            args = A(); args.model = a.model; args.slo = None; args.ctl_period = 0.25; args.max_workers = 5
            args.max_depth = 6; args.gpu_stressor = "yolov8n_fp32"; args.runtime = "pipeline"; args.stress_script = "cotenant.py"
            ctl = {"fixed-design": lambda: C.Fixed(parse(fixed)),
                   "edgeadart-typed": lambda: C.ProfilePoliteTyped(design, sat, g, slo)}[rt]()
            tr = run(args, phases, ctl, out, seed=seed, extra=dict(cooldown_s=t_cool, tj_start=tj0, alone=alone,
                                                                    timeline=a.timeline, fixed_design=fixed))
            allr = tr["records"]; miss = np.mean([r["dropped"] or r["lat"] > tr["slo"] for r in allr])
            t0 = tr["bounds"][1][1]; tel = [s for s in tr["telemetry"] if s["t"] >= t0]
            print(json.dumps(dict(timeline=a.timeline, model=a.model, rt=rt, seed=seed, miss=round(float(miss), 4),
                                  power=round(float(np.mean([s["power_w"] for s in tel])), 2), switches=tr["switches"])),
                  flush=True)
