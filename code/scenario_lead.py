import argparse, json, math, os, subprocess, sys
import numpy as np
import controllers as C
import controllers_yield3
import cotenant
import run as R
import yieldrt
from run import run, SLO, Stressors
from scenario import charac, saturation, cooldown
from scenario_r4 import profile2, LOADS
from scenario_heldout import cells_all
from scenario_yield import LAT_Y, TIMELINE_Y, YStressors, use_pipeline
from scenario_yield3 import LAT_D, TIMELINE_D, recording
from controllers_yield3 import Announced2
from yield_cells import YP, MARGIN, yield_config
from edgert import spec_of

LEAD = 0.5


def binom_sf(k, n, p):

    if k <= 0: return 1.0
    lp, lq, ln = math.log(p), math.log1p(-p), math.lgamma(n + 1)
    return max(0.0, 1.0 - sum(math.exp(ln - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq) for i in range(k)))


controllers_yield3.binom_sf = binom_sf


def kill_leftovers():

    found = []
    for line in subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True).stdout.splitlines():
        pid, _, cmd = line.strip().partition(" "); argv = cmd.split()
        if len(argv) > 1 and "python" in os.path.basename(argv[0]) and argv[1] in ("cotenant.py", "cotenant_y.py", "cotenant_lead.py"):
            try: os.kill(int(pid), 9); found.append(cmd)
            except ProcessLookupError: pass
    if found: yieldrt.clear_hints(); cotenant.clear()
    return found


class LStressors(YStressors):


    def set(self, cpu=0, gpu=0, mem=0, gpulat=None, cpulat=None):
        Stressors.set(self, cpu, gpu, mem, None, cpulat)
        if self.procs.get("ygpulat", (None, None))[1] != gpulat:
            self._kill("ygpulat")
            if gpulat:
                self.procs["ygpulat"] = ([subprocess.Popen([sys.executable, "cotenant_lead.py", "gpulat", gpulat, str(LEAD)],
                                                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                                           start_new_session=True)], gpulat)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--runtimes", default="announced2-yield,announced2-lead,announced2-yield-lead")
    ap.add_argument("--seeds", default="31,32,33,34,35"); ap.add_argument("--tdir", default="traces_lead")
    ap.add_argument("--cool-to", type=float, default=58.0); ap.add_argument("--cool-max", type=float, default=150.0)
    ap.add_argument("--dev", action="store_true", help="TIMELINE_D, with the design co-tenant only")
    a = ap.parse_args()
    rows1, cells1 = charac(a.model); sat = saturation(rows1)
    rows2, alone, cells = cells_all(a.model)
    alone |= {r["cond"]: r for r in map(json.loads, open(f"results/charac5_{a.model}.jsonl")) if r["cfg"] == "alone"}
    lat = LAT_D if a.dev else LAT_Y
    phases = [dict(dur=p["dur"], rate=round(p["load"] * sat, 1), **{k: p[k] for k in ("cpu", "gpu", "lat") if k in p})
              | lat.get(p.get("lat"), {}) for p in (TIMELINE_D if a.dev else TIMELINE_Y)]
    prof = profile2(rows2, sat); task = spec_of(a.model)["task"]; slo = SLO[task]; g = {p: prof[p]["g"] for p in prof}
    design = {k: v for k, v in cells.items() if k[0] in C.ProfilePoliteTyped.cond.values()}
    typed0 = C.ProfilePoliteTyped(design, sat, g, slo)
    table = {L: typed0.polite[("lat_gpu", L)] for L in LOADS}
    ytable = {L: yield_config(cells[("lat_gpu", L)], YP[task]) for L in LOADS}
    print("phases", phases); print("typed", {L: c.key() for L, c in table.items()}, "yield", {L: c.key() for L, c in ytable.items()},
                                   flush=True)
    os.makedirs(a.tdir, exist_ok=True)

    class A: pass
    rts = a.runtimes.split(",")
    for seed in map(int, a.seeds.split(",")):
        for rt in rts[seed % len(rts):] + rts[:seed % len(rts)]:
            left = kill_leftovers()
            if left: print("killed leftover co-tenants:", left, flush=True)
            t_cool, tj0 = cooldown(a.cool_to, a.cool_max)
            args = A(); args.model = a.model; args.slo = None; args.ctl_period = 0.25; args.max_workers = 5
            args.max_depth = 6; args.gpu_stressor = "yolov8n_fp32"; args.runtime = "pipeline"; args.stress_script = "cotenant.py"
            hints, made, ct_rel = yieldrt.Hints(), [], []
            cotenant.read_lat = recording(ct_rel)
            use_pipeline(MARGIN * slo, "auto", hints, g, sat, made)
            R.Stressors = LStressors if rt.endswith("-lead") else YStressors
            typed = C.ProfilePoliteTyped(design, sat, g, slo)
            ctl = Announced2(typed, table, slo, hints, ytable if "-yield" in rt else None, lambda: made[0])
            ctl.name = rt
            out = f"{a.tdir}/{a.model}_{rt}_s{seed}.json.gz"
            tr = run(args, phases, ctl, out, seed=seed,
                     extra=dict(cooldown_s=t_cool, tj_start=tj0, runtime=rt, alone=alone, ct_rel=ct_rel,
                                lead=LEAD if rt.endswith("-lead") else None, leftovers_killed=left))
            allr = tr["records"]; miss = np.mean([r["dropped"] or r["lat"] > tr["slo"] for r in allr])
            p99 = {}
            for pi, v in tr["ct_lat"].items():
                lat_ms = np.array([np.nan if x is None else x for x in v["lat_ms"]])
                if np.isfinite(lat_ms).any(): p99[phases[int(pi)]["lat"] + f"@{pi}"] = round(float(np.nanpercentile(lat_ms, 99)), 2)
            t0 = tr["bounds"][1][1]; tel = [s for s in tr["telemetry"] if s["t"] >= t0]
            row = dict(model=a.model, rt=rt, seed=seed, miss=round(float(miss), 4), lat_p99=p99,
                       power=round(float(np.mean([s["power_w"] for s in tel])), 2), switches=tr["switches"],
                       fallbacks=sum(1 for e in tr["ctl_events"] if len(e) > 1 and e[1] == "fallback"),
                       leftovers_killed=len(left), gate=made[0].stats if made else None)
            with open("results/lead_dev_stats.jsonl" if a.dev else "results/lead_tl_stats.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
