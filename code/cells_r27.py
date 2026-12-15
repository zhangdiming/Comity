import argparse, json, os, signal, subprocess, sys, time
import numpy as np
import controllers as C
import cotenant_drift, cotenant_probe, yieldrt, yieldrt10
from edgert import Engine, Config, spec_of
from telemetry import Telemetry
from run import load_images, SLO
from charac import measure
from charac2 import FIELDS
from scenario import charac, saturation
from scenario_r4 import charac2, profile2, LOADS
from yield_probe import ct_stats
from yield_cells import YP, MARGIN, Policy
from yield_cells6 import yield_config2
from yield_cells9 import dl_stats

ALL_MODELS = (
    "mobilenetv3_small", "efficientnet_lite0", "deit_tiny",
    "yolov8n", "yolo11n", "yolo11n_seg",
    "yolov8s", "yolo11s", "yolov8n_seg",
)
PART_ARMS = {
    "alg": ("typed", "yield2-old", "yield2-fix", "yield10"),
    "seg": ("typed", "yield10-G50", "yield10-Gp90"),
    "drift": ("typed", "static-grid", "pll-grid"),
}
DRIFT_PPM = 600.0


def reset_drift_anchor(seq):
    tmp = cotenant_drift.RESET + ".tmp"
    with open(tmp, "w") as fh:
        fh.write(str(seq))
    os.replace(tmp, cotenant_drift.RESET)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("alg", "seg", "drift"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--dur", type=float, default=None)
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--calib", default="results/r27_calib.json")
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    calib_file = "results/r27_calib_smoke.json" if (a.smoke and os.path.exists("results/r27_calib_smoke.json")) else a.calib
    calib = json.load(open(calib_file))
    neigh_tbl = calib["neigh"]

    dur = a.dur or (8.0 if a.smoke else (12.0 if a.part == "drift" else 6.5))
    reps = a.reps or (1 if a.smoke else (2 if a.part == "drift" else 3))
    warm = 0.6 if a.smoke else 0.8
    arms = PART_ARMS[a.part]
    cts = ["lat_d1"] if a.smoke else (["lat_d1", "lat_h4"] if a.part == "drift" else list(neigh_tbl.keys()))
    loads = (0.6,) if a.smoke else (0.35, 0.6)

    spec = spec_of(a.model); eng = Engine(f"models/{a.model}_fp16.engine"); imgs, _ = load_images(spec["task"])
    slo = SLO[spec["task"]]; rows1, _ = charac(a.model); sat = saturation(rows1)
    rows2, _, cells_d = charac2(a.model); prof = profile2(rows2, sat); g = {p: prof[p]["g"] for p in prof}
    typed = C.ProfilePoliteTyped({k: v for k, v in cells_d.items() if k[0] in C.ProfilePoliteTyped.cond.values()}, sat, g, slo)
    yp = YP[spec["task"]]
    hints = yieldrt10.Hints10(pll_on=False)
    pipe = yieldrt10.YieldPipeline10(eng, spec, Config("cpu", 1, 2), slo=slo, margin=MARGIN * slo, occ=g, sat=sat, hints=hints)
    tel = Telemetry().start()
    mi = ALL_MODELS.index(a.model)
    rng = np.random.default_rng(mi + 700 + {"alg": 0, "seg": 30, "drift": 60}[a.part])
    if len(cts) > 1:
        k0 = mi % len(cts); cts = cts[k0:] + cts[:k0]

    out_path = a.out or (f"results/smoke_r27_{a.part}.jsonl" if a.smoke else f"results/r27_{a.part}_cells.jsonl")
    kcell = 0
    seq = int(time.time() * 10)
    with open(out_path, "a") as f:
        def emit(row):
            f.write(json.dumps(row) + "\n"); f.flush()
            print(a.part, a.model, row["cotenant"], row["load"], row["arm"], row["cfg"],
                  "miss %s | ct p99 %.2f d15 %.3f | gated %s forced %s m_up %s" % (
                      None if row.get("miss") is None else round(row["miss"], 4),
                      row["ct_p99"], row["ct_dmiss1.5"],
                      row.get("gated"), row.get("forced"), row.get("m_up")), flush=True)

        for ct in cts:
            spec_ct = neigh_tbl[ct]["spec"]
            dls = {"1.5": neigh_tbl[ct]["d15_ms"], "2": neigh_tbl[ct]["d20_ms"]}
            period = 1.0 / float(spec_ct.split(":")[1])
            cotenant_probe.clear(); yieldrt.clear_hints()
            if a.part == "drift":
                seq += 1; reset_drift_anchor(seq)
                cmd = [sys.executable, "cotenant_drift.py", spec_ct, str(DRIFT_PPM)]
            else:
                cmd = [sys.executable, "cotenant_hint.py", spec_ct]
            p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            try:
                time.sleep(4.5 if a.smoke else 7.0)
                if not pipe.hints.read():
                    raise RuntimeError(f"{ct}: no hint")
                for load in loads:
                    Ld = min(LOADS, key=lambda v: abs(v - load))
                    rate = round(load * sat, 1)
                    c_typ = typed.polite[("lat_gpu", Ld)]
                    c_yld = yield_config2(cells_d[("lat_gpu", Ld)], yp)
                    for rep in range(reps):
                        k = (rep + kcell) % len(arms); order = arms[k:] + arms[:k]
                        for pos, arm in enumerate(order):
                            yl = arm != "typed"
                            c = c_yld if yl else c_typ
                            pipe.qmargin = yl; pipe.mode = "auto"; pipe.shift = 0.0; pipe.nowait = False
                            pipe.fix_c = (arm != "yield2-old")
                            pipe.budget_on = arm in ("yield10", "yield10-G50", "yield10-Gp90", "static-grid", "pll-grid")
                            pipe.g_quantile = 0.90 if arm == "yield10-Gp90" else 0.50
                            hints.j_adapt = yl
                            hints.pll_on = (arm == "pll-grid")
                            if a.part == "drift":
                                seq += 1; reset_drift_anchor(seq); time.sleep(0.08)
                            hints.reset_pll()
                            pipe.hints.items = pipe.hints.read()
                            pipe.reset_budget()
                            pipe.set_config(c); pipe.yield_on = yl
                            pol = None
                            if yl:
                                pol = Policy(pipe, c_yld, c_typ); pol.start()
                            measure(pipe, imgs, rate, slo, warm, tel, rng); pipe.reset_stats()
                            if pol:
                                pol.n = pol.ny = 0
                            t0 = time.perf_counter(); m = measure(pipe, imgs, rate, slo, dur, tel, rng); t1 = time.perf_counter()
                            if pol:
                                pol.done = True; pol.join(); m["yield_share"] = pol.share()
                            w = tel.window(dur); m.update({q: w.get(q) for q in FIELDS})
                            x = cotenant_probe.read(t0, t0 + dur)
                            if len(x) < 0.75 * dur / period:
                                raise RuntimeError(f"{ct} {arm}: only {len(x)} releases")
                            emit(dict(
                                part=a.part, model=a.model, cotenant=ct, load=load, rate=rate, rep=rep, pos=pos,
                                arm=arm, cfg=c.key(), **m, **ct_stats(x, period), **dl_stats(x, dls), **pipe.stats,
                                **pipe.budget_stats(t0, t1), G_ms=round(pipe.G(c.placement) * 1e3, 3),
                                pll_updates=hints.pll_updates, pll_max_ms=round(hints.pll_max_abs * 1e3, 3),
                            ))
                            pipe.yield_on = False; pipe.budget_on = False; hints.pll_on = False; pipe.reset_budget()
                    kcell += 1
            finally:
                os.killpg(p.pid, signal.SIGKILL); p.wait(); time.sleep(1.5)
    tel.stop(); pipe.stop(); cotenant_probe.clear(); yieldrt.clear_hints()
