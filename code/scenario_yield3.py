import argparse, json, os
import numpy as np
import controllers as C
import cotenant
import yieldrt
from run import run, SLO
from scenario import charac, saturation, cooldown
from scenario_r4 import profile2, LOADS
from scenario_heldout import cells_all
from scenario_yield import LAT_Y, TIMELINE_Y, use_pipeline
from controllers_yield import Announced
from controllers_yield3 import Announced2
from yield_cells import YP, MARGIN, yield_config
from edgert import spec_of

LAT_D = {"lat_gpu": dict(gpulat="yolov8n_fp16:60"), "lat_gpu_b": dict(gpulat="yolov8n_fp16:60.0")}

TIMELINE_D = [dict(p, lat=("lat_gpu_b" if i == 6 else "lat_gpu")) if "lat" in p else p for i, p in enumerate(TIMELINE_Y)]

_read_lat = cotenant.read_lat


def recording(store):

    def read_lat(kind, t0, t1):
        out = []
        for f in os.listdir(cotenant.SHM):
            if f.startswith(f"eatl_{kind}_"):
                with open(f"{cotenant.SHM}/{f}", "rb") as fh: b = fh.read()
                x = np.frombuffer(b[:len(b) // 16 * 16], dtype=[("t", "<f8"), ("l", "<f8")])
                out.append(x["t"][(x["t"] >= t0) & (x["t"] < t1)])
        t = np.sort(np.concatenate(out)) if out else np.zeros(0)
        store.append(dict(t0=t0, rel=[round(float(v - t0), 5) for v in t]))
        return _read_lat(kind, t0, t1)
    return read_lat


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--runtimes", default="announced-yield,announced2,announced2-yield")
    ap.add_argument("--seeds", default="26,27,28,29,30"); ap.add_argument("--tdir", default="traces_yield3")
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
            t_cool, tj0 = cooldown(a.cool_to, a.cool_max)
            args = A(); args.model = a.model; args.slo = None; args.ctl_period = 0.25; args.max_workers = 5
            args.max_depth = 6; args.gpu_stressor = "yolov8n_fp32"; args.runtime = "pipeline"; args.stress_script = "cotenant.py"
            hints, made, ct_rel = yieldrt.Hints(), [], []
            cotenant.read_lat = recording(ct_rel)
            use_pipeline(MARGIN * slo, "auto", hints, g, sat, made)
            typed = C.ProfilePoliteTyped(design, sat, g, slo)
            K = Announced if rt == "announced-yield" else Announced2
            ctl = K(typed, table, slo, hints, None if rt == "announced2" else ytable, lambda: made[0])
            ctl.name = rt
            out = f"{a.tdir}/{a.model}_{rt}_s{seed}.json.gz"
            tr = run(args, phases, ctl, out, seed=seed,
                     extra=dict(cooldown_s=t_cool, tj_start=tj0, runtime=rt, alone=alone, ct_rel=ct_rel))
            allr = tr["records"]; miss = np.mean([r["dropped"] or r["lat"] > tr["slo"] for r in allr])
            p99 = {}
            for pi, v in tr["ct_lat"].items():
                lat_ms = np.array([np.nan if x is None else x for x in v["lat_ms"]])
                if np.isfinite(lat_ms).any(): p99[phases[int(pi)]["lat"] + f"@{pi}"] = round(float(np.nanpercentile(lat_ms, 99)), 2)
            t0 = tr["bounds"][1][1]; tel = [s for s in tr["telemetry"] if s["t"] >= t0]
            row = dict(model=a.model, rt=rt, seed=seed, miss=round(float(miss), 4), lat_p99=p99,
                       power=round(float(np.mean([s["power_w"] for s in tel])), 2), switches=tr["switches"],
                       fallbacks=sum(1 for e in tr["ctl_events"] if len(e) > 1 and e[1] == "fallback"),
                       gate=made[0].stats if made else None)
            with open("results/y3dev_stats.jsonl" if a.dev else "results/yield3_tl_stats.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
