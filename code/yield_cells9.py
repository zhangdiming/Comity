import argparse, json, os, signal, subprocess, sys, time
import numpy as np
import controllers as C
import cotenant_probe, yieldrt, yieldrt9
from edgert import Engine, Config, spec_of
from telemetry import Telemetry
from run import load_images, SLO
from charac import measure
from charac2 import FIELDS
from scenario import charac, saturation
from scenario_r4 import charac2, profile2, LOADS
from yield_probe import ct_stats
from yield_cells import MODELS, YP, MARGIN, Policy
from yield_cells6 import yield_config2

ARMS = ("typed", "nowait", "yield2", "yield3")
MODELS9 = MODELS + ("yolov8n_seg",)

NEIGH = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "r24_neigh.json")))
LOADS9 = (0.35, 0.6)


def dl_stats(x, dls):
    lat = np.where(x["skip"] > 0, np.nan, x["t_done"] - x["t_rel"]) * 1e3
    out = {f"ct_dmiss{k}": float(np.mean(np.isnan(lat) | (lat > d))) if len(lat) else None for k, d in dls.items()}
    out["ct_lat"] = [None if np.isnan(v) else round(float(v), 3) for v in lat]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--dur", type=float, default=10.0)
    ap.add_argument("--reps", type=int, default=3); ap.add_argument("--neigh", default=",".join(NEIGH))
    ap.add_argument("--loads", default=None); ap.add_argument("--mps", choices=("low",), default=None)
    ap.add_argument("--arms", default=None); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.mps and (not os.environ.get("CUDA_MPS_PIPE_DIRECTORY") or os.environ.get("CUDA_MPS_CLIENT_PRIORITY") != "1"):
        raise SystemExit("--mps low: CUDA_MPS_PIPE_DIRECTORY and CUDA_MPS_CLIENT_PRIORITY=1 must be set")
    arms = ("mps-low",) if a.mps else tuple(a.arms.split(",")) if a.arms else ARMS
    spec = spec_of(a.model); eng = Engine(f"models/{a.model}_fp16.engine"); imgs, _ = load_images(spec["task"])
    slo = SLO[spec["task"]]; rows1, _ = charac(a.model); sat = saturation(rows1)
    rows2, alone_d, cells_d = charac2(a.model); prof = profile2(rows2, sat); g = {p: prof[p]["g"] for p in prof}
    typed = C.ProfilePoliteTyped({k: v for k, v in cells_d.items() if k[0] in C.ProfilePoliteTyped.cond.values()}, sat, g, slo)
    yp = YP[spec["task"]]
    pipe = yieldrt9.YieldPipeline9(eng, spec, Config("cpu", 1, 2), slo=slo, margin=MARGIN * slo, occ=g, sat=sat)
    tel = Telemetry().start(); mi = MODELS9.index(a.model)
    rng = np.random.default_rng(mi + 300 + (100 if a.mps else 0))
    cts = a.neigh.split(",")
    if len(cts) > 1: k0 = mi % len(cts); cts = cts[k0:] + cts[:k0]
    loads = tuple(float(x) for x in a.loads.split(",")) if a.loads else LOADS9
    ct_env = dict(os.environ, CUDA_MPS_CLIENT_PRIORITY="0") if a.mps else None
    kcell = 0
    with open(a.out or f"results/r24c1_cells_{a.model}.jsonl", "a") as f:
        def emit(row):
            f.write(json.dumps(row) + "\n"); f.flush()
            print(row["cotenant"], row["load"], row["arm"], row["cfg"], "miss %s | ct p99 %.2f dmiss %.3f %.3f | gated %s forced %s m_up %s" % (
                None if row.get("miss") is None else round(row["miss"], 4), row["ct_p99"], row["ct_dmiss1.5"],
                row["ct_dmiss2"], row.get("gated"), row.get("forced"), row.get("m_up")), flush=True)
        for ct in cts:
            spec_ct, dls = NEIGH[ct]["spec"], {"1.5": NEIGH[ct]["d15_ms"], "2": NEIGH[ct]["d20_ms"]}
            period = 1.0 / float(spec_ct.split(":")[1])
            cotenant_probe.clear(); yieldrt.clear_hints()
            p = subprocess.Popen([sys.executable, "cotenant_hint.py", spec_ct], stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL, start_new_session=True, env=ct_env)
            try:
                time.sleep(8.0)
                if not pipe.hints.read(): raise RuntimeError(f"{ct}: no hint")
                t0 = time.perf_counter(); time.sleep(a.dur); x = cotenant_probe.read(t0, t0 + a.dur)
                if len(x) < 0.8 * a.dur / period: raise RuntimeError(f"{ct}: neighbour logged {len(x)} releases alone")
                emit(dict(model=a.model, cotenant=ct, load=None, arm="alone-mps" if a.mps else "alone", cfg="alone",
                          mps=a.mps, **ct_stats(x, period), **dl_stats(x, dls), **{q: tel.window(a.dur).get(q) for q in FIELDS}))
                for load in loads:
                    Ld = min(LOADS, key=lambda v: abs(v - load)); rate = round(load * sat, 1)
                    cfg = {"typed": typed.polite[("lat_gpu", Ld)], "yield2": yield_config2(cells_d[("lat_gpu", Ld)], yp)}
                    cfg["nowait"] = cfg["yield3"] = cfg["yield2"]; cfg["mps-low"] = cfg["typed"]
                    for rep in range(a.reps):
                        k = (rep + kcell) % len(arms); order = arms[k:] + arms[:k]
                        for pos, arm in enumerate(order):
                            yl = arm in ("nowait", "yield2", "yield3")
                            pipe.qmargin = yl; pipe.mode = "auto"; pipe.shift = 0.0
                            pipe.nowait = arm == "nowait"; pipe.budget_on = arm == "yield3"; pipe.reset_budget()
                            pipe.set_config(cfg[arm]); pipe.yield_on = yl
                            pol = None
                            if yl: pol = Policy(pipe, cfg[arm], cfg["typed"]); pol.start()
                            measure(pipe, imgs, rate, slo, 1.0, tel, rng); pipe.reset_stats()
                            if pol: pol.n = pol.ny = 0
                            t0 = time.perf_counter(); m = measure(pipe, imgs, rate, slo, a.dur, tel, rng); t1 = time.perf_counter()
                            if pol: pol.done = True; pol.join(); m["yield_share"] = pol.share()
                            w = tel.window(a.dur); m.update({q: w.get(q) for q in FIELDS}); x = cotenant_probe.read(t0, t0 + a.dur)
                            if len(x) < 0.8 * a.dur / period: raise RuntimeError(f"{ct} {arm}: {len(x)} releases")
                            c = cfg[arm]
                            emit(dict(model=a.model, cotenant=ct, load=load, rate=rate, rep=rep, pos=pos, arm=arm, mps=a.mps,
                                      cfg=c.key(), **m, **ct_stats(x, period), **dl_stats(x, dls), **pipe.stats,
                                      **pipe.budget_stats(t0, t1), G_ms=pipe.G(c.placement) * 1e3,
                                      H_ms=pipe.H(c.placement) * 1e3, L_ms=pipe.L(c.placement) * 1e3))
                            pipe.yield_on = False; pipe.nowait = False; pipe.budget_on = False; pipe.reset_budget()
                    kcell += 1
            finally:
                os.killpg(p.pid, signal.SIGKILL); p.wait(); time.sleep(2.0)
    tel.stop(); pipe.stop(); cotenant_probe.clear(); yieldrt.clear_hints()
