import argparse, json, os, subprocess, sys, time
import numpy as np
import controllers as C
import cotenant
import run as R
import yieldrt
import scenario_lead
from run import run, SLO, Stressors
from scenario import charac, saturation, cooldown
from scenario_r4 import profile2, LOADS
from scenario_heldout import cells_all
from scenario_yield import TIMELINE_Y, YStressors, use_pipeline
from scenario_lead import LEAD
from controllers_yield3 import Announced2
from yield_cells import YP, MARGIN, yield_config
from charac3 import lat_stats
from telemetry import Telemetry
from edgert import spec_of

UNSEEN = ("lat_fast", "lat_vit", "lat_slow", "lat_jit", "lat_pair")
SPEC = {"lat_fast": "mobilenetv3_small_fp16:120", "lat_vit": "deit_tiny_fp16:50", "lat_slow": "yolov8s_fp16:20",
        "lat_jit": "yolo11n_fp16:50:j0.002", "lat_pair": "yolo11n_fp16:25:x2"}
SPEC_S = {"lat_d": "yolov8n_fp16:60", "lat_d_jit": "yolov8n_fp16:60:j0.002", "lat_d_pair": "yolov8n_fp16:30:x2"}
TIMELINE_US = [dict(dur=12, load=0.35), dict(dur=12, load=0.6, lat="lat_d"), dict(dur=12, load=0.6, lat="lat_d_jit"),
               dict(dur=12, load=0.6, lat="lat_d_pair")]
SCRIPTS = ("cotenant.py", "cotenant_y.py", "cotenant_lead.py", "cotenant_jitter.py", "cotenant_pair.py")


def timeline_u(seed):
    out, j = [], 0
    for p in TIMELINE_Y:
        if "lat" in p:
            out.append(dict(p, lat=UNSEEN[(j + seed - 36) % len(UNSEEN)])); j += 1
        else:
            out.append(p)
    return out


def pair_offset(seed):
    return 0.1 * ((seed - 36) % 5) + 0.1 * float(np.random.default_rng(seed).uniform())


def phase_spec(spec, seed, phase):

    if ":j" in spec: return f"{spec}:{10 * seed + phase}"
    if spec.endswith(":x2"): return f"{spec}:{pair_offset(seed):.4f}"
    return spec


def nproc(spec):
    return 2 if ":x2" in spec else 1


def _spawn(argv):
    return subprocess.Popen([sys.executable, *argv], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True)


def start(spec):

    f = spec.split(":"); mh = f"{f[0]}:{f[1]}"; lead = ["cotenant_lead.py", "gpulat", mh, str(LEAD)]
    if len(f) == 2: return [_spawn(lead)]
    if f[2].startswith("j"): return [_spawn(["cotenant_jitter.py", "gpulat", mh, str(LEAD), f[2][1:], f[3]])]
    if f[2] == "x2":
        first = _spawn(lead)
        return [first, _spawn(["cotenant_pair.py", "gpulat", mh, str(LEAD), str(first.pid), f[3]])]
    raise ValueError(spec)


def read_hints():

    out = []
    for f in os.listdir(yieldrt.SHM):
        if f.startswith(yieldrt.HINT) and not f.endswith(".tmp"):
            try:
                with open(f"{yieldrt.SHM}/{f}", "rb") as fh: out.append([int(f[len(yieldrt.HINT):]), *np.frombuffer(fh.read(24), "<f8").tolist()])
            except (OSError, ValueError):
                pass
    return sorted(out, key=lambda h: h[1])


class UStressors(YStressors):

    announced = []

    def set(self, cpu=0, gpu=0, mem=0, gpulat=None, cpulat=None):
        Stressors.set(self, cpu, gpu, mem, None, cpulat)
        if self.procs.get("ygpulat", (None, None))[1] != gpulat:
            self._kill("ygpulat")
            if gpulat:
                self.procs["ygpulat"] = (start(gpulat), gpulat)

    def stop(self):
        UStressors.announced.extend(read_hints()); super().stop()


def recording2(store):

    dt = [("t", "<f8"), ("l", "<f8")]

    def read_lat(kind, t0, t1):
        xs = []
        for f in os.listdir(cotenant.SHM):
            if f.startswith(f"eatl_{kind}_"):
                with open(f"{cotenant.SHM}/{f}", "rb") as fh: b = fh.read()
                x = np.frombuffer(b[:len(b) // 16 * 16], dtype=dt); xs.append(x[(x["t"] >= t0) & (x["t"] < t1)])
        x = np.sort(np.concatenate(xs), order="t") if xs else np.zeros(0, dtype=dt)
        store.append(dict(t0=t0, rel=[round(float(v - t0), 5) for v in x["t"]]))
        return x["l"].copy()
    return read_lat


def kill_leftovers():

    found = []
    for line in subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True).stdout.splitlines():
        pid, _, cmd = line.strip().partition(" "); argv = cmd.split()
        if len(argv) > 1 and "python" in os.path.basename(argv[0]) and argv[1] in SCRIPTS:
            try: os.kill(int(pid), 9); found.append(cmd)
            except ProcessLookupError: pass
    if found: yieldrt.clear_hints(); cotenant.clear()
    return found


def alone_window(label, spec, start=8.0, dur=20.0):

    hz = float(spec.split(":")[1]); n = nproc(spec)
    tel = Telemetry().start(); st = UStressors(script="cotenant.py"); UStressors.announced = ann = []
    st.set(gpulat=spec); time.sleep(start)
    t0 = time.perf_counter(); time.sleep(dur); w = tel.window(dur)
    lat = recording2([])("gpu", t0, t0 + dur)
    st.stop(); tel.stop()
    s = lat_stats(lat, 1 / hz)
    if s["ct_n"] < 0.8 * n * dur * hz:
        raise RuntimeError(f"{label}: co-tenant logged {s['ct_n']} releases in {dur} s")
    return dict(cond=label, cfg="alone", spec=spec, period_ms=1e3 / hz, window_s=dur, gpu_load=w.get("gpu_load"),
                power_w=w.get("power_w"), announced=ann, **s)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--runtimes", default="announced2-yield-lead,announced2-lead")
    ap.add_argument("--seeds", default="36,37,38,39,40"); ap.add_argument("--tdir", default="traces_unseen")
    ap.add_argument("--cool-to", type=float, default=58.0); ap.add_argument("--cool-max", type=float, default=150.0)
    ap.add_argument("--smoke", action="store_true", help="TIMELINE_US with the design co-tenant, seed 99, crash check")
    a = ap.parse_args()
    if a.smoke and a.seeds == "36,37,38,39,40": a.seeds = "99"
    rows1, cells1 = charac(a.model); sat = saturation(rows1)
    rows2, alone, cells = cells_all(a.model)
    alone |= {r["cond"]: r for r in map(json.loads, open(f"results/charac5_{a.model}.jsonl")) if r["cfg"] == "alone"}
    specs = SPEC_S if a.smoke else SPEC
    prof = profile2(rows2, sat); task = spec_of(a.model)["task"]; slo = SLO[task]; g = {p: prof[p]["g"] for p in prof}
    design = {k: v for k, v in cells.items() if k[0] in C.ProfilePoliteTyped.cond.values()}
    typed0 = C.ProfilePoliteTyped(design, sat, g, slo)
    table = {L: typed0.polite[("lat_gpu", L)] for L in LOADS}
    ytable = {L: yield_config(cells[("lat_gpu", L)], YP[task]) for L in LOADS}
    print("typed", {L: c.key() for L, c in table.items()}, "yield", {L: c.key() for L, c in ytable.items()}, flush=True)
    os.makedirs(a.tdir, exist_ok=True)
    stats = "results/unseen_smoke_stats.jsonl" if a.smoke else "results/unseen_tl_stats.jsonl"


    left = kill_leftovers()
    if left: print("killed leftover co-tenants:", left, flush=True)
    t_cool, tj0 = cooldown(a.cool_to, a.cool_max); new_alone, pair_alone = {}, {}
    seeds = list(map(int, a.seeds.split(",")))
    windows = [(label, spec, None) for label, spec in specs.items() if not spec.endswith(":x2")] + \
              [(label, spec, s) for label, spec in specs.items() if spec.endswith(":x2") for s in seeds]
    for label, spec, s in windows:
        r = alone_window(label if s is None else f"{label}@{s}", phase_spec(spec, 0 if s is None else s, 0))
        r.update(model=a.model, cooldown_s=t_cool, tj_start=tj0, leftovers_killed=len(left))
        if s is None: new_alone[label] = r
        else: pair_alone[(label, s)] = r
        with open("results/alone_unseen_smoke.jsonl" if a.smoke else f"results/alone_unseen_{a.model}.jsonl", "a") as f:
            f.write(json.dumps(r) + "\n")
        print(r["cond"], "alone", {k: r[k] for k in ("ct_n",) if k in r} if a.smoke else
              {k: r.get(k) for k in ("ct_n", "ct_p50", "ct_p99", "gpu_load")}, flush=True)
    alone |= new_alone

    class A: pass
    rts = a.runtimes.split(",")
    for seed in seeds:
        tl = TIMELINE_US if a.smoke else timeline_u(seed)
        phases = [dict(dur=p["dur"], rate=round(p["load"] * sat, 1), **{k: p[k] for k in ("cpu", "gpu", "lat") if k in p})
                  | ({"gpulat": phase_spec(specs[p["lat"]], seed, i)} if "lat" in p else {})
                  for i, p in enumerate(tl)]
        alone_s = alone | {label: r for (label, s), r in pair_alone.items() if s == seed}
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
            use_pipeline(MARGIN * slo, "auto", hints, g, sat, made)
            R.Stressors = UStressors
            typed = C.ProfilePoliteTyped(design, sat, g, slo)
            ctl = Announced2(typed, table, slo, hints, ytable if "-yield" in rt else None, lambda: made[0])
            ctl.name = rt
            out = f"{a.tdir}/{a.model}_{rt}_s{seed}.json.gz"
            tr = run(args, phases, ctl, out, seed=seed,
                     extra=dict(cooldown_s=t_cool, tj_start=tj0, runtime=rt, alone=alone_s, ct_rel=ct_rel, lead=LEAD,
                                announced=ann, leftovers_killed=left, timeline=[p.get("lat") for p in tl]))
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
