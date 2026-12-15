import argparse, json, os, signal, subprocess, sys
import numpy as np
import controllers as C
import run as R
import yieldrt
from run import run, SLO, Stressors
from scenario import COND, charac, parse, saturation, cooldown
from scenario_r4 import profile2, LOADS
from scenario_heldout import LAT_H, cells_all
from scenario_heavy import LAT_X
from controllers_yield import Announced
from yield_cells import YP, MARGIN, yield_config
from edgert import spec_of

LAT_Y = LAT_H | LAT_X | {"lat_gpu": dict(gpulat="yolov8n_fp16:60")}
TIMELINE_Y = [dict(dur=15, load=0.35), dict(dur=15, load=0.6, lat="lat_h1"), dict(dur=15, load=0.6, gpu=1),
              dict(dur=15, load=0.35, lat="lat_h3"), dict(dur=15, load=0.35, cpu=4), dict(dur=15, load=0.8, lat="lat_h2"),
              dict(dur=15, load=0.6, lat="lat_h4"), dict(dur=15, load=0.35, cpu=4, gpu=1),
              dict(dur=15, load=0.6, lat="lat_h2"), dict(dur=15, load=0.6)]
TIMELINE_S = [dict(dur=12, load=0.35), dict(dur=12, load=0.6, lat="lat_gpu"), dict(dur=12, load=0.6, gpu=1),
              dict(dur=12, load=0.35, lat="lat_gpu")]


class YStressors(Stressors):


    def set(self, cpu=0, gpu=0, mem=0, gpulat=None, cpulat=None):
        super().set(cpu, gpu, mem, None, cpulat)
        if self.procs.get("ygpulat", (None, None))[1] != gpulat:
            self._kill("ygpulat")
            if gpulat:
                self.procs["ygpulat"] = ([subprocess.Popen([sys.executable, "cotenant_y.py", "gpulat", gpulat],
                                                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                                           start_new_session=True)], gpulat)

    def stop(self):
        super().stop(); yieldrt.clear_hints()


R.Stressors = YStressors


def use_pipeline(margin, mode, hints, occ, sat, made):

    def make(eng, spec, cfg, **kw):
        p = yieldrt.YieldPipeline(eng, spec, cfg, margin=margin, hints=hints, occ=occ, sat=sat, **kw); p.mode = mode
        made.append(p)
        return p
    R.Pipeline = make


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--runtimes", default="edgeadart-typed,announced,announced-yield,announced-react")
    ap.add_argument("--seeds", default="21,22,23,24,25"); ap.add_argument("--tdir", default="traces_yield")
    ap.add_argument("--cool-to", type=float, default=58.0); ap.add_argument("--cool-max", type=float, default=150.0)
    ap.add_argument("--smoke", action="store_true", help="TIMELINE_S, with the design co-tenant only")
    a = ap.parse_args()
    rows1, cells1 = charac(a.model); sat = saturation(rows1)
    rows2, alone, cells = cells_all(a.model)
    alone |= {r["cond"]: r for r in map(json.loads, open(f"results/charac5_{a.model}.jsonl")) if r["cfg"] == "alone"}
    phases = [dict(dur=p["dur"], rate=round(p["load"] * sat, 1), **{k: p[k] for k in ("cpu", "gpu", "lat") if k in p})
              | LAT_Y.get(p.get("lat"), {}) for p in (TIMELINE_S if a.smoke else TIMELINE_Y)]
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
            t_cool, tj0 = cooldown(a.cool_to, a.cool_max)
            args = A(); args.model = a.model; args.slo = None; args.ctl_period = 0.25; args.max_workers = 5
            args.max_depth = 6; args.gpu_stressor = "yolov8n_fp32"; args.runtime = "pipeline"; args.stress_script = "cotenant.py"
            hints, made = yieldrt.Hints(), []
            use_pipeline(MARGIN * slo, "react" if rt == "announced-react" else "auto", hints, g, sat, made)
            typed = C.ProfilePoliteTyped(design, sat, g, slo)
            ctl = typed if rt == "edgeadart-typed" else Announced(typed, table, slo, hints, None if rt == "announced" else ytable,
                                                                  lambda: made[0])
            ctl.name = rt
            out = f"{a.tdir}/{a.model}_{rt}_s{seed}.json.gz"
            tr = run(args, phases, ctl, out, seed=seed, extra=dict(cooldown_s=t_cool, tj_start=tj0, runtime=rt, alone=alone))
            allr = tr["records"]; miss = np.mean([r["dropped"] or r["lat"] > tr["slo"] for r in allr])
            p99 = {}
            for pi, v in tr["ct_lat"].items():
                lat = np.array([np.nan if x is None else x for x in v["lat_ms"]])
                if np.isfinite(lat).any(): p99[phases[int(pi)]["lat"] + f"@{pi}"] = round(float(np.nanpercentile(lat, 99)), 2)
            t0 = tr["bounds"][1][1]; tel = [s for s in tr["telemetry"] if s["t"] >= t0]
            row = dict(model=a.model, rt=rt, seed=seed, miss=round(float(miss), 4), lat_p99=p99,
                       power=round(float(np.mean([s["power_w"] for s in tel])), 2), switches=tr["switches"],
                       gate=made[0].stats if made else None)
            with open(f"{a.tdir}/stats.jsonl" if a.smoke else "results/yield_tl_stats.jsonl", "a") as f: f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
