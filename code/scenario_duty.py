import argparse, json, os, subprocess, sys
import numpy as np
import controllers as C
import run as R
from run import run, SLO, Stressors
from scenario import COND, charac, parse, saturation, cooldown
from scenario_r4 import charac2, polite_choice, profile2, LOADS
from edgert import spec_of

BE_MODEL, BE_PERIOD = "yolov8n_fp32", 1.0
BE_DUTY = {"be_lo": 0.25, "be_hi": 0.45}
BE_X = {k: f"{BE_MODEL}:{BE_PERIOD}:{d}" for k, d in BE_DUTY.items()}
TIMELINE_D = [dict(dur=15, load=0.35), dict(dur=15, load=0.6, be="be_lo"), dict(dur=15, load=0.6, gpu=1),
              dict(dur=15, load=0.6, be="be_lo"), dict(dur=15, load=0.35, cpu=4), dict(dur=15, load=0.6, be="be_hi"),
              dict(dur=15, load=0.35, be="be_lo"), dict(dur=15, load=0.35, cpu=4, gpu=1),
              dict(dur=15, load=0.35, be="be_hi"), dict(dur=15, load=0.6)]


class DutyStressors(Stressors):


    def set(self, cpu=0, gpu=0, mem=0, gpulat=None, cpulat=None):
        d = gpu if isinstance(gpu, str) else None
        super().set(cpu, 0 if d else gpu, mem, gpulat, cpulat)
        if self.procs.get("duty", (None, None))[1] != d:
            self._kill("duty")
            if d:
                self.procs["duty"] = ([subprocess.Popen([sys.executable, "cotenant_duty.py", d], stdout=subprocess.DEVNULL,
                                                        stderr=subprocess.DEVNULL, start_new_session=True)], d)


R.Stressors = DutyStressors


def cells_duty(model):

    rows, alone, cells = charac2(model)
    for l in open(f"results/charac6_{model}.jsonl"):
        r = json.loads(l)
        if r["cfg"] == "alone": alone[r["cond"]] = r
        else: cells[(r["cond"], r["load"])][r["cfg"]] = r
    return rows, alone, cells


def true_cell(tl):

    return ("gpu1" if tl.get("be") else COND(tl)), min(LOADS, key=lambda x: abs(x - tl["load"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--runtimes", default="async-best,oracle-polite,edgeadart,edgeadart-typed,known-kind")
    ap.add_argument("--seeds", default="16,17,18,19,20"); ap.add_argument("--tdir", default="traces_duty")
    ap.add_argument("--cool-to", type=float, default=58.0); ap.add_argument("--cool-max", type=float, default=150.0)
    a = ap.parse_args()
    rows1, cells1 = charac(a.model); sat = saturation(rows1)
    rows2, alone, cells = cells_duty(a.model)
    phases = [dict(dur=p["dur"], rate=round(p["load"] * sat, 1), **{k: p[k] for k in ("cpu", "gpu", "be") if k in p})
              | ({"gpu": BE_X[p["be"]]} if p.get("be") else {}) for p in TIMELINE_D]
    for k, v in BE_X.items(): alone[f"gpu{v}"] = alone[k]
    nominal = min(set.intersection(*[set(cells1[k]) for k in cells1 if k[0] == "nominal"]),
                  key=lambda c: (np.mean([cells1[k][c]["miss"] for k in cells1 if k[0] == "nominal"]),
                                 np.mean([cells1[k][c]["p95"] or 1e9 for k in cells1 if k[0] == "nominal"])))
    pc = [(cond, cells[(cond, min(LOADS, key=lambda x: abs(x - tl["load"])))])
          for tl in TIMELINE_D for cond in [tl.get("be") or COND(tl)]]
    polite = [polite_choice(c, alone, cond) for cond, c in pc]
    common = set.intersection(*[set(c) for _, c in pc])
    best_fixed = min(common, key=lambda k: (np.mean([c[k]["miss"] for _, c in pc]), np.mean([c[k]["p95"] or 1e9 for _, c in pc])))
    prof = profile2(rows2, sat); slo = SLO[spec_of(a.model)["task"]]; g = {p: prof[p]["g"] for p in prof}
    design = lambda conds: {k: v for k, v in cells.items() if k[0] in conds}
    told = C.ProfilePoliteTyped(design(C.ProfilePoliteTyped.cond.values()), sat, g, slo)
    known = [told.polite[true_cell(tl)].key() for tl in TIMELINE_D]
    print("phases", phases); print("nominal", nominal, "hindsight", best_fixed); print("polite", polite)
    print("known-kind", known, flush=True)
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
                   "edgeadart": lambda: C.ProfilePolite(design(C.COND.values()), sat, g, slo),
                   "edgeadart-typed": lambda: C.ProfilePoliteTyped(design(C.ProfilePoliteTyped.cond.values()), sat, g, slo),
                   "known-kind": lambda: C.PhaseOracle([parse(k) for k in known])}[rt]()
            out = f"{a.tdir}/{a.model}_{rt}_s{seed}.json.gz"
            tr = run(args, phases, ctl, out, seed=seed, extra=dict(cooldown_s=t_cool, tj_start=tj0, alone=alone))
            allr = tr["records"]; miss = np.mean([r["dropped"] or r["lat"] > tr["slo"] for r in allr])
            starts = [b for p, b in tr["bounds"] if p >= 0]; ends = starts[1:] + [tr["duration"]]; thr = {}
            for pi, (t0, t1) in enumerate(zip(starts, ends)):
                lab = TIMELINE_D[pi].get("be")
                xs = [s["ct_gpu_rate"] for s in tr["telemetry"] if t0 + 1.0 <= s["t"] < t1 and s.get("ct_gpu_rate") is not None]
                if lab and xs and alone[lab].get("ct_gpu_rate"): thr[f"{lab}@{pi}"] = round(float(np.mean(xs)) / alone[lab]["ct_gpu_rate"], 3)
            t0 = tr["bounds"][1][1]; tel = [s for s in tr["telemetry"] if s["t"] >= t0]
            print(json.dumps(dict(model=a.model, rt=rt, seed=seed, miss=round(float(miss), 4), ct_thr=thr,
                                  power=round(float(np.mean([s["power_w"] for s in tel])), 2), switches=tr["switches"])),
                  flush=True)
