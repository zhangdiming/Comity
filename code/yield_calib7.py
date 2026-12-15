import argparse, json, os, signal, subprocess, sys, time
import numpy as np
import controllers as C
import cotenant_probe, yieldrt, yieldrt6
from edgert import Engine, Config, spec_of
from telemetry import Telemetry
from run import load_images, SLO
from charac import measure
from charac2 import FIELDS
from scenario import charac, saturation
from scenario_r4 import charac2, profile2, LOADS
from yield_probe import ct_stats
from yield_cells import MODELS, HELDOUT, DESIGN, YP, MARGIN, Policy
from yield_cells6 import yield_config2

MODELS7 = MODELS + ("yolov8s", "yolo11s")
ARMS = ("typed", "yield2")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--dur", type=float, default=10.0)
    ap.add_argument("--reps", type=int, default=3); ap.add_argument("--cotenants", default="lat_h1,lat_h2,lat_h3,lat_h4")
    ap.add_argument("--loads", default=None); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    arms = ARMS; mi = MODELS7.index(a.model)
    spec = spec_of(a.model); eng = Engine(f"models/{a.model}_fp16.engine"); imgs, _ = load_images(spec["task"])
    slo = SLO[spec["task"]]; rows1, _ = charac(a.model); sat = saturation(rows1)
    rows2, alone_d, cells_d = charac2(a.model); prof = profile2(rows2, sat); g = {p: prof[p]["g"] for p in prof}
    typed = C.ProfilePoliteTyped({k: v for k, v in cells_d.items() if k[0] in C.ProfilePoliteTyped.cond.values()}, sat, g, slo)
    yp = YP[spec["task"]]
    pipe = yieldrt6.YieldPipeline6(eng, spec, Config("cpu", 1, 2), margin=MARGIN * slo, occ=g, sat=sat)
    tel = Telemetry().start(); rng = np.random.default_rng(mi)
    cts = a.cotenants.split(",")
    if len(cts) > 1: k0 = mi % len(cts); cts = cts[k0:] + cts[:k0]
    with open(a.out or f"results/y7_calib_{a.model}.jsonl", "a") as f:
        def emit(row):
            f.write(json.dumps(row) + "\n"); f.flush()
            print(row["cotenant"], row["load"], row["arm"], row["cfg"], "miss %s p99 %s | ct p99 %.2f miss %.3f | gated %s forced %s qforced %s" % (
                None if row.get("miss") is None else round(row["miss"], 3), None if row.get("p99") is None else round(row["p99"], 1),
                row["ct_p99"], row["ct_miss"], row.get("gated"), row.get("forced"), row.get("qforced")), flush=True)
        for ct in cts:
            spec_ct, src, loads = (HELDOUT | DESIGN)[ct]; period = 1.0 / float(spec_ct.split(":")[1])
            if a.loads: loads = tuple(float(x) for x in a.loads.split(","))
            cotenant_probe.clear(); yieldrt.clear_hints()
            p = subprocess.Popen([sys.executable, "cotenant_hint.py", spec_ct], stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL, start_new_session=True)
            try:
                time.sleep(8.0)
                if not pipe.hints.read(): raise RuntimeError(f"{ct}: no hint")
                t0 = time.perf_counter(); time.sleep(a.dur); x = cotenant_probe.read(t0, t0 + a.dur)
                if len(x) < 0.8 * a.dur / period: raise RuntimeError(f"{ct}: co-tenant logged {len(x)} releases alone")
                emit(dict(model=a.model, cotenant=ct, load=None, arm="alone", cfg="alone", mps=None,
                          **ct_stats(x, period), **{q: tel.window(a.dur).get(q) for q in FIELDS}))
                for load in loads:
                    Ld = min(LOADS, key=lambda x: abs(x - load)); rate = round(load * sat, 1)
                    cfg = {"typed": typed.polite[("lat_gpu", Ld)], "yield2": yield_config2(cells_d[("lat_gpu", Ld)], yp)}
                    for rep in range(a.reps):
                        order = arms[rep % len(arms):] + arms[:rep % len(arms)]
                        for arm in order:
                            c = cfg[arm]
                            pipe.qmargin = arm == "yield2"
                            pipe.shift = 0.0; pipe.mode = "auto"
                            pipe.set_config(c); pipe.yield_on = arm == "yield2"
                            pipe.reset_limiter()
                            pol = None
                            if arm == "yield2": pol = Policy(pipe, cfg[arm], cfg["typed"]); pol.start()
                            measure(pipe, imgs, rate, slo, 1.0, tel, rng); pipe.reset_stats()
                            if pol: pol.n = pol.ny = 0
                            t0 = time.perf_counter(); m = measure(pipe, imgs, rate, slo, a.dur, tel, rng); t1 = time.perf_counter()
                            if pol: pol.done = True; pol.join(); m["yield_share"] = pol.share()
                            w = tel.window(a.dur); m.update({q: w.get(q) for q in FIELDS}); x = cotenant_probe.read(t0, t0 + a.dur)
                            if len(x) < 0.8 * a.dur / period: raise RuntimeError(f"{ct} {arm}: {len(x)} releases")
                            emit(dict(model=a.model, cotenant=ct, load=load, rate=rate, rep=rep, arm=arm, cfg=cfg[arm].key(),
                                      mps=None, **m, **ct_stats(x, period), **pipe.stats, G_ms=pipe.G(c.placement) * 1e3,
                                      H_ms=pipe.H(c.placement) * 1e3, L_ms=pipe.L(c.placement) * 1e3))
                            pipe.yield_on = False; pipe.mode = "auto"
            finally:
                os.killpg(p.pid, signal.SIGKILL); p.wait(); time.sleep(2.0)
    tel.stop(); pipe.stop(); cotenant_probe.clear(); yieldrt.clear_hints()
