import argparse, json, os, sys, time
import numpy as np
import controllers as C
import cotenant
import run as R
import yieldrt, yieldrt6
import scenario_lead
from run import run, SLO
from scenario import charac, saturation, cooldown
from scenario_r4 import charac2, profile2, LOADS
from scenario_yield import TIMELINE_Y
from scenario_lead import LEAD
from scenario_unseen import UStressors, recording2, kill_leftovers, alone_window, nproc
from controllers_yield3 import Announced2
from yield_cells import YP, MARGIN
from yield_cells6 import yield_config2
from edgert import spec_of

Y7 = ("lat_n1", "lat_n2", "lat_n3", "lat_n4", "lat_n5")
SPEC = {"lat_n1": "mobilenetv3_small_fp32:90", "lat_n2": "deit_tiny_fp16:80", "lat_n3": "efficientnet_lite0_fp32:60",
        "lat_n4": "yolov8n_fp32:30", "lat_n5": "yolo11s_fp16:25"}
SPEC_S = {"lat_d": "yolov8n_fp16:60"}
TIMELINE_7S = [dict(dur=12, load=0.35), dict(dur=12, load=0.6, lat="lat_d"), dict(dur=12, load=0.6),
               dict(dur=12, load=0.35, lat="lat_d")]
YES, NO = "announced2-yield2-lead", "announced2-lead"


def timeline_7(seed):
    out, j = [], 0
    for p in TIMELINE_Y:
        if "lat" in p:
            out.append(dict(p, lat=Y7[(j + seed - 41) % len(Y7)])); j += 1
        else:
            out.append(p)
    return out


def use_pipeline6(margin, hints, occ, sat, made):

    def make(eng, spec, cfg, **kw):
        p = yieldrt6.YieldPipeline6(eng, spec, cfg, margin=margin, hints=hints, occ=occ, sat=sat, **kw)
        p.mode = "auto"; p.qmargin = True
        made.append(p)
        return p
    R.Pipeline = make


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--runtimes", default=f"{YES},{NO}")
    ap.add_argument("--seeds", default="41,42,43,44,45"); ap.add_argument("--tdir", default="traces_y7")
    ap.add_argument("--cool-to", type=float, default=58.0); ap.add_argument("--cool-max", type=float, default=150.0)
    ap.add_argument("--smoke", action="store_true", help="TIMELINE_7S with the design co-tenant, seed 99, crash check")
    ap.add_argument("--neighbours", action="store_true", help="the five Y7 co-tenants alone, counts only")
    a = ap.parse_args()
    if a.neighbours:
        left = kill_leftovers()
        for label, spec in SPEC.items():
            r = alone_window(label, spec, start=8.0, dur=5.0)
            print(label, spec, "releases", r["ct_n"], "of about", round(nproc(spec) * 5.0 * float(spec.split(":")[1])),
                  "announcements", len(r["announced"]), flush=True)
        sys.exit(0)
    if a.smoke and a.seeds == "41,42,43,44,45": a.seeds = "99"
    rows1, cells1 = charac(a.model); sat = saturation(rows1)
    rows2, alone, cells = charac2(a.model)
    specs = SPEC_S if a.smoke else SPEC
    prof = profile2(rows2, sat); task = spec_of(a.model)["task"]; slo = SLO[task]; g = {p: prof[p]["g"] for p in prof}
    design = {k: v for k, v in cells.items() if k[0] in C.ProfilePoliteTyped.cond.values()}
    typed0 = C.ProfilePoliteTyped(design, sat, g, slo)
    table = {L: typed0.polite[("lat_gpu", L)] for L in LOADS}
    ytable = {L: yield_config2(cells[("lat_gpu", L)], YP[task]) for L in LOADS}
    print("typed", {L: c.key() for L, c in table.items()}, "yield2", {L: c.key() for L, c in ytable.items()}, flush=True)
    os.makedirs(a.tdir, exist_ok=True)
    stats = "results/y7_smoke_stats.jsonl" if a.smoke else "results/y7_tl_stats.jsonl"

    left = kill_leftovers()
    if left: print("killed leftover co-tenants:", left, flush=True)
    t_cool, tj0 = cooldown(a.cool_to, a.cool_max); new_alone = {}
    seeds = list(map(int, a.seeds.split(",")))
    for label, spec in specs.items():
        r = alone_window(label, spec)
        r.update(model=a.model, cooldown_s=t_cool, tj_start=tj0, leftovers_killed=len(left)); new_alone[label] = r
        with open("results/alone_y7_smoke.jsonl" if a.smoke else f"results/alone_y7_{a.model}.jsonl", "a") as f:
            f.write(json.dumps(r) + "\n")
        print(r["cond"], "alone", {k: r[k] for k in ("ct_n",)} if a.smoke else
              {k: r.get(k) for k in ("ct_n", "ct_p50", "ct_p99", "gpu_load")}, flush=True)
    alone |= new_alone

    class A: pass
    rts = a.runtimes.split(",")
    for seed in seeds:
        tl = TIMELINE_7S if a.smoke else timeline_7(seed)
        phases = [dict(dur=p["dur"], rate=round(p["load"] * sat, 1), **{k: p[k] for k in ("cpu", "gpu", "lat") if k in p})
                  | ({"gpulat": specs[p["lat"]]} if "lat" in p else {})
                  for i, p in enumerate(tl)]
        print("seed", seed, "phases", phases, flush=True)
        for rt in rts[seed % len(rts):] + rts[:seed % len(rts)]:
            left = kill_leftovers()
            if left: print("killed leftover co-tenants:", left, flush=True)
            t_cool, tj0 = cooldown(a.cool_to, a.cool_max)
            args = A(); args.model = a.model; args.slo = None; args.ctl_period = 0.25; args.max_workers = 5
            args.max_depth = 6; args.gpu_stressor = "yolov8n_fp32"; args.runtime = "pipeline"; args.stress_script = "cotenant.py"
            hints, made, ct_rel = yieldrt.Hints(), [], []
            UStressors.announced = ann = []
            cotenant.read_lat = recording2(ct_rel)
            use_pipeline6(MARGIN * slo, hints, g, sat, made)
            R.Stressors = UStressors
            typed = C.ProfilePoliteTyped(design, sat, g, slo)
            ctl = Announced2(typed, table, slo, hints, ytable if "-yield" in rt else None, lambda: made[0])
            ctl.name = rt
            out = f"{a.tdir}/{a.model}_{rt}_s{seed}.json.gz"
            tr = run(args, phases, ctl, out, seed=seed,
                     extra=dict(cooldown_s=t_cool, tj_start=tj0, runtime=rt, alone=alone, ct_rel=ct_rel, lead=LEAD,
                                announced=ann, leftovers_killed=left, timeline=[p.get("lat") for p in tl],
                                ytable={str(L): c.key() for L, c in ytable.items()}))
            allr = tr["records"]; miss = np.mean([r["dropped"] or r["lat"] > tr["slo"] for r in allr])
            p99 = {}
            for pi, v in tr["ct_lat"].items():
                lat_ms = np.array([np.nan if x is None else x for x in v["lat_ms"]])
                if np.isfinite(lat_ms).any(): p99[phases[int(pi)]["lat"] + f"@{pi}"] = round(float(np.nanpercentile(lat_ms, 99)), 2)
            t0 = tr["bounds"][1][1]; tel = [s for s in tr["telemetry"] if s["t"] >= t0]
            row = dict(model=a.model, rt=rt, seed=seed, power=round(float(np.mean([s["power_w"] for s in tel])), 2),
                       switches=tr["switches"], fallbacks=sum(1 for e in tr["ctl_events"] if len(e) > 1 and e[1] == "fallback"),
                       announcements=len(ann), jobs={str(k): len(v["rel"]) for k, v in zip(sorted(map(int, tr["ct_lat"])), ct_rel)},
                       leftovers_killed=len(left), gate=made[0].stats if made else None)
            if not a.smoke: row.update(miss=round(float(miss), 4), lat_p99=p99)
            with open(stats, "a") as f: f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
