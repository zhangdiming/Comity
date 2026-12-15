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
from scenario_r4 import charac2, polite_choice, profile2, LOADS
from yield_probe import ct_stats, FEAS
from yield_cells import MODELS, HELDOUT, DESIGN, YP, MARGIN, Policy, held_cells, yield_config

ARMS = ("typed", "oracle", "yield", "yield2", "aimd")
THETA, KAPPA = 0.1, 1.0


def yield_config2(cell, placement):

    feas = FEAS(list(cell.values()))
    rs = [r for r in cell.values() if r["placement"] == placement and r["depth"] >= 2]
    ok = [r for r in feas if r["placement"] == placement and r["depth"] >= 2 and r.get("ct_p99") is not None]
    b = min(ok, key=lambda r: r["ct_p99"]) if ok else min(rs, key=lambda r: r["miss"])
    return Config(placement, b["workers"], b["depth"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--dur", type=float, default=10.0)
    ap.add_argument("--reps", type=int, default=3); ap.add_argument("--cotenants", default="lat_h1,lat_h2,lat_h3,lat_h4")
    ap.add_argument("--arms", default=None); ap.add_argument("--loads", default=None)
    ap.add_argument("--mps", choices=("eq", "low"), default=None); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.mps:
        want = "1" if a.mps == "low" else "0"
        if not os.environ.get("CUDA_MPS_PIPE_DIRECTORY") or os.environ.get("CUDA_MPS_CLIENT_PRIORITY") != want:
            raise SystemExit(f"--mps {a.mps}: CUDA_MPS_PIPE_DIRECTORY and CUDA_MPS_CLIENT_PRIORITY={want} must be set")
        arms = ("mps-" + a.mps,)
    else:
        arms = tuple(a.arms.split(",")) if a.arms else ARMS
    spec = spec_of(a.model); eng = Engine(f"models/{a.model}_fp16.engine"); imgs, _ = load_images(spec["task"])
    slo = SLO[spec["task"]]; rows1, _ = charac(a.model); sat = saturation(rows1)
    rows2, alone_d, cells_d = charac2(a.model); prof = profile2(rows2, sat); g = {p: prof[p]["g"] for p in prof}
    typed = C.ProfilePoliteTyped({k: v for k, v in cells_d.items() if k[0] in C.ProfilePoliteTyped.cond.values()}, sat, g, slo)
    yp = YP[spec["task"]]
    pipe = yieldrt6.YieldPipeline6(eng, spec, Config("cpu", 1, 2), margin=MARGIN * slo, occ=g, sat=sat)
    tel = Telemetry().start(); rng = np.random.default_rng(MODELS.index(a.model) + (100 if a.mps else 0))
    cts = a.cotenants.split(",")
    if not a.mps and len(cts) > 1: k0 = MODELS.index(a.model) % len(cts); cts = cts[k0:] + cts[:k0]
    ct_env = dict(os.environ, CUDA_MPS_CLIENT_PRIORITY="0") if a.mps else None
    with open(a.out or f"results/yield6_cells_{a.model}.jsonl", "a") as f:
        def emit(row):
            f.write(json.dumps(row) + "\n"); f.flush()
            print(row["cotenant"], row["load"], row["arm"], row["cfg"], "miss %s p99 %s | ct p99 %.2f miss %.3f | gated %s forced %s qforced %s r %s" % (
                None if row.get("miss") is None else round(row["miss"], 3), None if row.get("p99") is None else round(row["p99"], 1),
                row["ct_p99"], row["ct_miss"], row.get("gated"), row.get("forced"), row.get("qforced"), row.get("aimd_r")), flush=True)
        for ct in cts:
            spec_ct, src, loads = (HELDOUT | DESIGN)[ct]; period = 1.0 / float(spec_ct.split(":")[1])
            if a.loads: loads = tuple(float(x) for x in a.loads.split(","))
            alone_h, cells_h = held_cells(a.model, src)
            cotenant_probe.clear(); yieldrt.clear_hints()
            p = subprocess.Popen([sys.executable, "cotenant_hint.py", spec_ct], stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL, start_new_session=True, env=ct_env)
            try:
                time.sleep(8.0)
                if not pipe.hints.read(): raise RuntimeError(f"{ct}: no hint")
                t0 = time.perf_counter(); time.sleep(a.dur); x = cotenant_probe.read(t0, t0 + a.dur)
                if len(x) < 0.8 * a.dur / period: raise RuntimeError(f"{ct}: co-tenant logged {len(x)} releases alone")
                emit(dict(model=a.model, cotenant=ct, load=None, arm="alone-mps" if a.mps else "alone", cfg="alone",
                          mps=a.mps, **ct_stats(x, period), **{q: tel.window(a.dur).get(q) for q in FIELDS}))
                for load in loads:
                    Ld = min(LOADS, key=lambda x: abs(x - load)); rate = round(load * sat, 1)
                    cfg = {"typed": typed.polite[("lat_gpu", Ld)],
                           "oracle": Config(*C._parts(polite_choice(cells_h[(ct, load)], alone_h, ct))),
                           "yield": yield_config(cells_d[("lat_gpu", Ld)], yp),
                           "yield2": yield_config2(cells_d[("lat_gpu", Ld)], yp)}
                    for arm in arms:
                        if arm.startswith("aimd"): cfg[arm] = cfg["yield2"]
                        if arm.startswith("mps"): cfg[arm] = cfg["typed"]
                    for rep in range(a.reps):
                        order = arms[rep % len(arms):] + arms[:rep % len(arms)]
                        for arm in order:
                            c = cfg[arm]; aimd = arm.startswith("aimd")
                            if aimd:
                                th, ka = (map(float, arm.split("@")[1].split(":")) if "@" in arm else (THETA, KAPPA))
                                pipe.theta, pipe.kappa = th, ka
                                c = yieldrt.YConfig(c.placement, c.workers, c.depth, yld=True)
                            pipe.qmargin = arm in ("yield2",) or aimd
                            pipe.shift = 0.0; pipe.mode = "aimd" if aimd else "auto"
                            pipe.set_config(c); pipe.yield_on = aimd or arm in ("yield", "yield2")
                            pipe.reset_limiter()
                            pol = None
                            if arm in ("yield", "yield2"): pol = Policy(pipe, cfg[arm], cfg["typed"]); pol.start()
                            measure(pipe, imgs, rate, slo, 1.0, tel, rng); pipe.reset_stats()
                            if pol: pol.n = pol.ny = 0
                            t0 = time.perf_counter(); m = measure(pipe, imgs, rate, slo, a.dur, tel, rng); t1 = time.perf_counter()
                            if pol: pol.done = True; pol.join(); m["yield_share"] = pol.share()
                            if aimd: m.update(pipe.limiter_stats(t0, t1))
                            w = tel.window(a.dur); m.update({q: w.get(q) for q in FIELDS}); x = cotenant_probe.read(t0, t0 + a.dur)
                            if len(x) < 0.8 * a.dur / period: raise RuntimeError(f"{ct} {arm}: {len(x)} releases")
                            emit(dict(model=a.model, cotenant=ct, load=load, rate=rate, rep=rep, arm=arm, cfg=cfg[arm].key(),
                                      mps=a.mps, **m, **ct_stats(x, period), **pipe.stats, G_ms=pipe.G(c.placement) * 1e3,
                                      H_ms=pipe.H(c.placement) * 1e3, L_ms=pipe.L(c.placement) * 1e3))
                            pipe.yield_on = False; pipe.mode = "auto"
            finally:
                os.killpg(p.pid, signal.SIGKILL); p.wait(); time.sleep(2.0)
    tel.stop(); pipe.stop(); cotenant_probe.clear(); yieldrt.clear_hints()
