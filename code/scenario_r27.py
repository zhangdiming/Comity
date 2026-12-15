import argparse, json, os, time
import numpy as np
import controllers as C
import cotenant
import run as R
import scenario_lead
import yieldrt, yieldrt10
from run import run, SLO
from scenario import charac, parse, saturation, cooldown
from scenario_r4 import charac2, profile2, LOADS
from scenario_lead import LEAD
from scenario_unseen import UStressors, recording2, kill_leftovers
from controllers_yield10 import Announced10
from yield_cells import YP, MARGIN
from yield_cells6 import yield_config2
from edgert import spec_of

P_ORDER = ("lat_d1", "lat_d2", "lat_h1", "lat_h4")
BASE_TL = [
    dict(dur=4, load=0.35),
    dict(dur=14, load=0.60, pslot=0),
    dict(dur=6, load=0.60, gpu=1),
    dict(dur=14, load=0.35, pslot=1),
    dict(dur=6, load=0.35, cpu=4),
    dict(dur=14, load=0.80, pslot=2),
    dict(dur=14, load=0.60, pslot=3),
]
SMOKE_TL = [
    dict(dur=4, load=0.35),
    dict(dur=13, load=0.60, pslot=0),
    dict(dur=5, load=0.60, gpu=1),
    dict(dur=13, load=0.35, pslot=0),
]


def build_timeline(seed, smoke=False):
    src = SMOKE_TL if smoke else BASE_TL
    out = []
    for p in src:
        if "pslot" in p:
            nb = "lat_d1" if smoke else P_ORDER[(p["pslot"] + seed - 46) % len(P_ORDER)]
            out.append(dict(dur=p["dur"], load=p["load"], lat=nb))
        else:
            out.append(dict(p))
    return out


def use_pipeline10(slo, margin, hints, occ, sat, rt, made):
    def make(eng, spec, cfg, **kw):
        p = yieldrt10.YieldPipeline10(
            eng, spec, cfg, slo=slo, margin=margin, hints=hints, occ=occ, sat=sat,
            fix_c=(rt != "noloop"),
            g_quantile=(0.90 if rt == "comity-Gp90" else 0.50),
            pll_on=(rt in ("comity-full", "comity-Gp90")),
            j_adapt=(rt in ("comity-full", "comity-Gp90")),
            **kw,
        )
        p.mode = "auto"
        p.qmargin = True
        p.budget_on = rt in ("comity-full", "comity-Gp90", "naive-stack")
        made.append(p)
        return p
    R.Pipeline = make


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--runtimes", default="fixed-no-yield,noloop,comity-full")
    ap.add_argument("--seeds", default="46,47,48")
    ap.add_argument("--calib", default="results/r27_calib.json")
    ap.add_argument("--tdir", default="traces_r27")
    ap.add_argument("--cool-to", type=float, default=58.0)
    ap.add_argument("--cool-max", type=float, default=120.0)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    if a.smoke and a.seeds == "46,47,48":
        a.seeds = "99"
    calib_file = "results/r27_calib_smoke.json" if (a.smoke and os.path.exists("results/r27_calib_smoke.json")) else a.calib
    calib = json.load(open(calib_file))
    neigh_tbl = calib["neigh"]
    fixed_key = calib["fixed_design"][a.model]

    rows1, _ = charac(a.model); sat = saturation(rows1)
    rows2, alone_d, cells = charac2(a.model)
    prof = profile2(rows2, sat); task = spec_of(a.model)["task"]; slo = SLO[task]
    g = {p: prof[p]["g"] for p in prof}
    fixed_cfg = parse(fixed_key)
    table = {L: fixed_cfg for L in LOADS}
    ytable = {L: yield_config2(cells[("lat_gpu", L)], YP[task]) for L in LOADS}

    tdir = "traces_r27_smoke" if a.smoke else a.tdir
    os.makedirs(tdir, exist_ok=True)
    stats_path = "results/smoke_r27_tl.jsonl" if a.smoke else "results/r27_tl_stats.jsonl"

    class A:
        pass

    rts = a.runtimes.split(",")
    seeds = [int(x) for x in a.seeds.split(",")]
    for seed in seeds:
        tl = build_timeline(seed, smoke=a.smoke)
        phases = [
            dict(dur=p["dur"], rate=round(p["load"] * sat, 1), **{k: p[k] for k in ("cpu", "gpu", "lat") if k in p})
            | ({"gpulat": neigh_tbl[p["lat"]]["spec"]} if "lat" in p else {})
            for p in tl
        ]
        for rt in rts[seed % len(rts):] + rts[:seed % len(rts)]:
            out = f"{tdir}/{a.model}_{rt}_s{seed}.json.gz"
            if a.skip_existing and os.path.exists(out):
                print("skip", out, flush=True); continue
            left = kill_leftovers()
            t_cool, tj0 = cooldown(a.cool_to, a.cool_max)
            args = A(); args.model = a.model; args.slo = None; args.ctl_period = 0.25
            args.max_workers = 5; args.max_depth = 6; args.gpu_stressor = "yolov8n_fp32"
            args.runtime = "pipeline"; args.stress_script = "cotenant.py"

            hints = yieldrt10.Hints10(
                pll_on=rt in ("comity-full", "comity-Gp90"),
                j_adapt=rt in ("comity-full", "comity-Gp90"),
            )
            made, ct_rel = [], []
            UStressors.announced = ann = []
            cotenant.read_lat = recording2(ct_rel)
            use_pipeline10(slo, MARGIN * slo, hints, g, sat, rt, made)
            R.Stressors = UStressors

            inner = C.Fixed(fixed_cfg)
            if rt == "fixed-no-yield":
                ctl = inner; ctl.name = rt
            else:
                sat_g = rt in ("comity-full", "comity-Gp90")
                ctl = Announced10(inner, table, slo, hints, sat, ytable=ytable, pipe=lambda: made[0],
                                  sat_gate=sat_g, reset_on_ann=sat_g)
                ctl.name = rt

            tr = run(args, phases, ctl, out, warmup=2.0, seed=seed,
                     extra=dict(cooldown_s=t_cool, tj_start=tj0, runtime=rt, fixed_design=fixed_key,
                                calib_neigh=neigh_tbl, calib_be=calib["be"], ct_rel=ct_rel, lead=LEAD,
                                announced=ann, leftovers_killed=left))

            allr = tr["records"]
            miss = float(np.mean([r["dropped"] or r["lat"] > tr["slo"] for r in allr])) if allr else 0.0
            per_phase = {}
            d15_list, r99_list = [], []
            for pi_s, v in sorted(tr["ct_lat"].items(), key=lambda kv: int(kv[0])):
                pi = int(pi_s)
                nb = phases[pi].get("lat")
                if not nb:
                    continue
                d15 = neigh_tbl[nb]["d15_ms"]
                d20 = neigh_tbl[nb]["d20_ms"]
                ap99 = neigh_tbl[nb]["alone"]["p99"]
                raw = v["lat_ms"]
                arr = np.array([np.nan if x is None else float(x) for x in raw])
                if len(arr) == 0:
                    continue
                dm15 = float(np.mean(np.isnan(arr) | (arr > d15)))
                dm20 = float(np.mean(np.isnan(arr) | (arr > d20)))
                fin = arr[np.isfinite(arr)]
                p99 = float(np.percentile(fin, 99)) if len(fin) else float("nan")
                p75 = float(np.percentile(fin, 75)) if len(fin) else float("nan")
                p50 = float(np.percentile(fin, 50)) if len(fin) else float("nan")
                per_phase[f"{nb}@{pi}"] = dict(
                    nb=nb, phase=pi, load=tl[pi]["load"], n=len(arr),
                    dmiss15=round(dm15, 5), dmiss20=round(dm20, 5),
                    p50_ms=round(p50, 3), p75_ms=round(p75, 3), p99_ms=round(p99, 3),
                    r99=round(p99 / ap99, 4) if ap99 else None,
                )
                d15_list.append(dm15); r99_list.append(p99 / ap99)


            bounds = dict(tr["bounds"])
            be_gpu_rel, be_cpu_rel = [], []
            for pi, ph in enumerate(tl):
                t_a = bounds.get(pi, 0.0)
                t_b = bounds.get(pi + 1, tr["duration"])
                ts = [s for s in tr["telemetry"] if t_a + 1.0 <= s["t"] < t_b]
                if ph.get("gpu") and calib["be"]["gpu1"].get("ct_gpu_rate"):
                    rates = [s["ct_gpu_rate"] for s in ts if s.get("ct_gpu_rate") is not None]
                    if rates:
                        be_gpu_rel.append(float(np.mean(rates)) / calib["be"]["gpu1"]["ct_gpu_rate"])
                if ph.get("cpu") and calib["be"]["cpu4"].get("ct_cpu_rate"):
                    rates = [s["ct_cpu_rate"] for s in ts if s.get("ct_cpu_rate") is not None]
                    if rates:
                        be_cpu_rel.append(float(np.mean(rates)) / calib["be"]["cpu4"]["ct_cpu_rate"])

            t0 = tr["bounds"][1][1]
            tel = [s for s in tr["telemetry"] if s["t"] >= t0]
            p_obj = made[0] if made else None
            bstat = p_obj.budget_stats(0, 1e12) if p_obj else {}
            row = dict(
                model=a.model, rt=rt, seed=seed, fixed_cfg=fixed_key,
                miss=round(miss, 5),
                dmiss15_mean=round(float(np.mean(d15_list)), 5) if d15_list else None,
                r99_mean=round(float(np.mean(r99_list)), 4) if r99_list else None,
                be_gpu_thr=round(float(np.mean(be_gpu_rel)), 4) if be_gpu_rel else None,
                be_cpu_thr=round(float(np.mean(be_cpu_rel)), 4) if be_cpu_rel else None,
                fallbacks=sum(1 for e in tr["ctl_events"] if len(e) > 1 and e[1] == "fallback"),
                switches=tr["switches"],
                power_w=round(float(np.mean([s["power_w"] for s in tel if s.get("power_w") is not None])), 2),
                gpu_mhz_mean=round(float(np.mean([s["gpu_mhz"] for s in tel if s.get("gpu_mhz") is not None])), 1),
                temp_max_c=round(float(max(s["temp_c"] for s in tel if s.get("temp_c") is not None)), 1),
                per_phase=per_phase,
                gate=p_obj.stats if p_obj else None,
                margin_mean=bstat.get("margin_mean"),
                margin_max=bstat.get("margin_max"),
            )
            with open(stats_path, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(json.dumps({k: row[k] for k in ("model", "rt", "seed", "miss", "dmiss15_mean", "r99_mean", "fallbacks", "gpu_mhz_mean")}), flush=True)
