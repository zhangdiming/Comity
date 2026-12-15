import argparse, json, os, signal, subprocess, sys, time
import numpy as np
import controllers as C
import cotenant
import run as R
import scenario_lead
import scenario_unseen
import yieldrt11
from run import run, SLO, Stressors
from scenario import charac, parse, saturation, cooldown
from scenario_r4 import charac2, profile2, LOADS
from scenario_lead import LEAD
from scenario_unseen import UStressors, recording2, kill_leftovers
from controllers_yield10 import Announced10
from yield_cells import YP, MARGIN
from yield_cells6 import yield_config2
from edgert import spec_of

P_ORDER = ("lat_t1", "lat_t2", "lat_t3", "lat_t4")
BASE_TL = [
    dict(dur=4, frac=0.50),
    dict(dur=9, frac=0.75, pslot=0),
    dict(dur=5, frac=0.75, gpu=1),
    dict(dur=9, frac=0.50, pslot=1),
    dict(dur=9, frac=0.85, pslot=2),
    dict(dur=10, frac=0.75, pslot=3),
]
SMOKE_TL = [
    dict(dur=3, frac=0.50),
    dict(dur=8, frac=0.75, pslot=0),
    dict(dur=4, frac=0.75, gpu=1),
    dict(dur=8, frac=0.85, pslot=0),
]


def build_timeline(seed, smoke=False):
    src = SMOKE_TL if smoke else BASE_TL
    out = []
    for p in src:
        if "pslot" in p:
            nb = "lat_t1" if smoke else P_ORDER[(p["pslot"] + seed - 71) % len(P_ORDER)]
            out.append(dict(dur=p["dur"], frac=p["frac"], lat=nb))
        else:
            out.append(dict(p))
    return out


class MPSStressors(UStressors):


    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._ct_env = dict(os.environ, CUDA_MPS_CLIENT_PRIORITY="0")

    def set(self, cpu=0, gpu=0, mem=0, gpulat=None, cpulat=None):
        want = {"cpu": cpu, "gpu": gpu, "mem": mem, "gpulat": None, "cpulat": cpulat}
        for k, v in want.items():
            if self.procs.get(k, (None, 0))[1] != v:
                self._kill(k)
                if v:
                    arg = self.gpu_model if k == "gpu" else str(v)
                    procs = [subprocess.Popen([sys.executable, self.script, k, arg], stdout=subprocess.DEVNULL,
                                              stderr=subprocess.DEVNULL, start_new_session=True, env=self._ct_env)
                             for _ in range(v if k == "gpu" else 1)]
                    self.procs[k] = (procs, v)
        if mem:
            time.sleep(0.5)
        if self.procs.get("ygpulat", (None, None))[1] != gpulat:
            self._kill("ygpulat")
            if gpulat:
                f = gpulat.split(":"); mh = f"{f[0]}:{f[1]}"
                p = subprocess.Popen([sys.executable, "cotenant_lead.py", "gpulat", mh, str(LEAD)],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                     start_new_session=True, env=self._ct_env)
                self.procs["ygpulat"] = ([p], gpulat)


def use_pipeline11_r30(slo, margin, hints, occ, sat, rt, made):
    def make(eng, spec, cfg, **kw):
        is_comity = rt in ("comity-full", "comity-nowait", "comity-reactive")
        p = yieldrt11.YieldPipeline11(
            eng, spec, cfg, slo=slo, margin=margin, hints=hints, occ=occ, sat=sat,
            fix_c=True,
            g_quantile=0.50,
            pll_on=(rt in ("comity-full", "comity-nowait")),
            j_adapt=(rt in ("comity-full", "comity-nowait")),
            **kw,
        )
        p.mode = "react" if rt == "comity-reactive" else "auto"
        p.qmargin = True
        p.nowait = (rt == "comity-nowait")
        p.budget_on = is_comity
        made.append(p)
        return p
    R.Pipeline = make


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--runtimes", default=None)
    ap.add_argument("--mps", choices=("low",), default=None)
    ap.add_argument("--seeds", default="71,72,73")
    ap.add_argument("--calib", default="results/r30_calib.json")
    ap.add_argument("--tdir", default=None)
    ap.add_argument("--cool-to", type=float, default=58.0)
    ap.add_argument("--cool-max", type=float, default=120.0)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    if a.mps and (not os.environ.get("CUDA_MPS_PIPE_DIRECTORY") or os.environ.get("CUDA_MPS_CLIENT_PRIORITY") != "1"):
        raise SystemExit("--mps low: CUDA_MPS_PIPE_DIRECTORY and CUDA_MPS_CLIENT_PRIORITY=1 must be set")

    if a.smoke and a.seeds == "71,72,73":
        a.seeds = "99"

    calib_file = "results/r30_calib_smoke.json" if (a.smoke and os.path.exists("results/r30_calib_smoke.json")) else a.calib
    calib = json.load(open(calib_file))
    adm = calib["admission"][a.model]
    admitted = bool(adm["admit_yielding"])
    neigh_tbl = calib["neigh"]
    fixed_key = calib["fixed_design"][a.model]
    lam_op = float(adm["lam_op"])
    sat_dvfs = float(adm["sat_dvfs"])
    sat_1020 = float(adm["sat_1020"])

    if a.mps:
        rts = ["mps-low"]
    elif a.runtimes:
        rts = a.runtimes.split(",")
    elif admitted:
        rts = ["fixed-no-yield", "comity-nowait", "comity-reactive", "comity-full"]
    else:
        rts = ["fixed-no-yield", "comity-full"]

    rows2, _, cells = charac2(a.model)
    prof = profile2(rows2, sat_1020); task = spec_of(a.model)["task"]; slo = SLO[task]
    g = {p: prof[p]["g"] for p in prof}
    fixed_cfg = parse(fixed_key)
    table = {L: fixed_cfg for L in LOADS}
    ytable = {L: yield_config2(cells[("lat_gpu", L)], YP[task]) for L in LOADS}

    tdir = a.tdir or ("traces_r30_smoke" if a.smoke else "traces_r30_admit")
    os.makedirs(tdir, exist_ok=True)
    stats_path = "results/smoke_r30_admit.jsonl" if a.smoke else "results/r30_admit_stats.jsonl"

    class A:
        pass

    seeds = [int(x) for x in a.seeds.split(",")]
    for seed in seeds:
        tl = build_timeline(seed, smoke=a.smoke)
        phases = [
            dict(dur=p["dur"], rate=round(p["frac"] * lam_op, 1), **{k: p[k] for k in ("cpu", "gpu", "lat") if k in p})
            | ({"gpulat": neigh_tbl[p["lat"]]["spec"]} if "lat" in p else {})
            for p in tl
        ]
        order = rts[seed % len(rts):] + rts[:seed % len(rts)]
        for rt in order:
            out = f"{tdir}/{a.model}_{rt}_s{seed}.json.gz"
            if a.skip_existing and os.path.exists(out):
                print("skip", out, flush=True); continue
            left = kill_leftovers()
            t_cool, tj0 = cooldown(a.cool_to, a.cool_max)
            args = A(); args.model = a.model; args.slo = None; args.ctl_period = 0.25
            args.max_workers = 5; args.max_depth = 6; args.gpu_stressor = "yolov8n_fp32"
            args.runtime = "pipeline"; args.stress_script = "cotenant.py"

            is_comity = rt in ("comity-full", "comity-nowait", "comity-reactive")
            hints = yieldrt11.Hints11(
                pll_on=(rt in ("comity-full", "comity-nowait")),
                j_adapt=(rt in ("comity-full", "comity-nowait")),
                backend="c", active_gate=True,
            )
            made, ct_rel = [], []
            UStressors.announced = ann = []
            cotenant.read_lat = recording2(ct_rel)
            use_pipeline11_r30(slo, MARGIN * slo, hints, g, sat_dvfs, rt, made)
            R.Stressors = MPSStressors if a.mps else UStressors

            inner = C.Fixed(fixed_cfg)
            if rt in ("fixed-no-yield", "mps-low"):
                ctl = inner; ctl.name = rt
            else:
                ctl = Announced10(inner, table, slo, hints, sat_dvfs, ytable=ytable, pipe=lambda: made[0],
                                  sat_gate=True, reset_on_ann=True)
                ctl.name = rt

            tr = run(args, phases, ctl, out, warmup=2.0, seed=seed,
                     extra=dict(regime="prospective_admit", admitted=admitted, mps=a.mps,
                                lam_op=lam_op, sat_dvfs=sat_dvfs, sat_1020=sat_1020,
                                cooldown_s=t_cool, tj_start=tj0, runtime=rt, fixed_design=fixed_key,
                                calib_neigh=neigh_tbl, calib_be=calib["be"], ct_rel=ct_rel, lead=LEAD,
                                announced=ann, leftovers_killed=left))

            allr = tr["records"]
            miss = float(np.mean([r["dropped"] or r["lat"] > tr["slo"] for r in allr])) if allr else 0.0
            own_by_phase = {}
            for pi in range(len(tl)):
                pr = [r for r in allr if r["phase"] == pi]
                own_by_phase[str(pi)] = round(float(np.mean([r["dropped"] or r["lat"] > tr["slo"] for r in pr])), 5) if pr else 0.0

            per_phase = {}
            dp_list, r99p_list = [], []
            for pi_s, v in sorted(tr["ct_lat"].items(), key=lambda kv: int(kv[0])):
                pi = int(pi_s)
                nb = phases[pi].get("lat")
                if not nb:
                    continue
                per_ms = neigh_tbl[nb]["period_ms"]
                ap99 = neigh_tbl[nb]["alone"]["p99"]
                raw = v["lat_ms"]
                arr = np.array([np.nan if x is None else float(x) for x in raw])
                if len(arr) == 0:
                    continue
                dmp = float(np.mean(np.isnan(arr) | (arr > per_ms)))
                fin = arr[np.isfinite(arr)]
                p99 = float(np.percentile(fin, 99)) if len(fin) else float("nan")
                p75 = float(np.percentile(fin, 75)) if len(fin) else float("nan")
                p50 = float(np.percentile(fin, 50)) if len(fin) else float("nan")
                per_phase[f"{nb}@{pi}"] = dict(
                    nb=nb, phase=pi, frac=tl[pi]["frac"], n=len(arr),
                    dmiss_period=round(dmp, 5),
                    p50_ms=round(p50, 3), p75_ms=round(p75, 3), p99_ms=round(p99, 3),
                    r99_podgov=round(p99 / ap99, 4) if ap99 else None,
                )
                dp_list.append(dmp); r99p_list.append(p99 / ap99)

            bounds = dict(tr["bounds"])
            be_gpu_rel = []
            for pi, ph in enumerate(tl):
                t_a = bounds.get(pi, 0.0)
                t_b = bounds.get(pi + 1, tr["duration"])
                ts = [s for s in tr["telemetry"] if t_a + 1.0 <= s["t"] < t_b]
                if ph.get("gpu") and calib["be"]["gpu1"].get("ct_gpu_rate"):
                    rates = [s["ct_gpu_rate"] for s in ts if s.get("ct_gpu_rate") is not None]
                    if rates:
                        be_gpu_rel.append(float(np.mean(rates)) / calib["be"]["gpu1"]["ct_gpu_rate"])

            t0 = tr["bounds"][1][1]
            tel = [s for s in tr["telemetry"] if s["t"] >= t0]
            mhz_by_phase = {}
            for pi in range(len(tl)):
                t_a = bounds.get(pi, 0.0); t_b = bounds.get(pi + 1, tr["duration"])
                ts = [s["gpu_mhz"] for s in tr["telemetry"] if t_a + 1.0 <= s["t"] < t_b and s.get("gpu_mhz") is not None]
                mhz_by_phase[str(pi)] = round(float(np.mean(ts)), 1) if ts else None

            p_obj = made[0] if made else None
            bstat = p_obj.budget_stats(0, 1e12) if p_obj else {}
            ovh = p_obj.overhead_stats() if p_obj else {}
            row = dict(
                regime="prospective_admit", model=a.model, admitted=admitted, rt=rt, mps=a.mps, seed=seed,
                fixed_cfg=fixed_key, lam_op=lam_op, sat_dvfs=sat_dvfs, sat_1020=sat_1020,
                miss=round(miss, 5), own_by_phase=own_by_phase,
                dmiss_period_mean=round(float(np.mean(dp_list)), 5) if dp_list else None,
                r99_podgov_mean=round(float(np.mean(r99p_list)), 4) if r99p_list else None,
                be_gpu_thr=round(float(np.mean(be_gpu_rel)), 4) if be_gpu_rel else None,
                fallbacks=sum(1 for e in tr["ctl_events"] if len(e) > 1 and e[1] == "fallback"),
                switches=tr["switches"],
                power_w=round(float(np.mean([s["power_w"] for s in tel if s.get("power_w") is not None])), 2),
                gpu_mhz_mean=round(float(np.mean([s["gpu_mhz"] for s in tel if s.get("gpu_mhz") is not None])), 1),
                mhz_by_phase=mhz_by_phase,
                temp_max_c=round(float(max(s["temp_c"] for s in tel if s.get("temp_c") is not None)), 1),
                per_phase=per_phase,
                gate=p_obj.stats if p_obj else None,
                margin_mean=bstat.get("margin_mean"),
                margin_max=bstat.get("margin_max"),
                tracker_cpu_ms=ovh.get("tracker_cpu_ms"),
                submitter_cpu_ms=ovh.get("submitter_cpu_ms"),
            )
            with open(stats_path, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(json.dumps({k: row[k] for k in ("model", "admitted", "rt", "seed", "miss", "dmiss_period_mean",
                                                  "r99_podgov_mean", "gpu_mhz_mean", "fallbacks")}), flush=True)
