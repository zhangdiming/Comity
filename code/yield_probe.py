import argparse, json, os, signal, subprocess, sys, time
import numpy as np
import cotenant_probe, yieldrt
from edgert import Engine, Config, spec_of
from telemetry import Telemetry
from run import load_images, SLO
from charac import measure
from charac2 import FIELDS
from scenario import charac, saturation

R = "results"
FEAS = lambda rs: [r for r in rs if r["miss"] <= min(x["miss"] for x in rs) + 0.005 and r["miss"] <= 0.02]


def cell_configs(model, cond, load):
    rows = [json.loads(l) for l in open(f"{R}/charac3_{model}.jsonl")]
    cell = [r for r in rows if r["cond"] == cond and r.get("load") == load and r["cfg"] != "alone"]
    ok = FEAS(cell); out = {}
    for p in ("gpud", "gpur"):
        xs = [r for r in ok if r["placement"] == p and r.get("ct_p99") is not None]
        if xs:
            b = min(xs, key=lambda r: r["ct_p99"]); out[p] = Config(p, b["workers"], b["depth"])
    return out


def ct_stats(x, period):
    lat = np.where(x["skip"] > 0, np.nan, x["t_done"] - x["t_rel"]) * 1e3
    miss = float(np.mean(np.isnan(lat) | (lat > period * 1e3))) if len(lat) else None
    g = (x["g_e"] - x["g_s"])[x["skip"] == 0]
    return dict(ct_n=int(len(lat)), ct_p50=float(np.nanpercentile(lat, 50)), ct_p99=float(np.nanpercentile(lat, 99)),
                ct_miss=miss, ct_skip=int(x["skip"].sum()), ct_gpu_ms=float(np.median(g)) if len(g) else None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--loads", default="0.35,0.6")
    ap.add_argument("--dur", type=float, default=10.0); ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--cotenant", default="yolov8n_fp16:60"); ap.add_argument("--cond", default="lat_gpu")
    ap.add_argument("--settings", default="m10,m10q0"); ap.add_argument("--guard", type=float, default=0.5e-3)
    ap.add_argument("--placements", default="gpud,gpur"); ap.add_argument("--yield-placements", default="gpur")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    spec = spec_of(a.model); eng = Engine(f"models/{a.model}_fp16.engine"); imgs, _ = load_images(spec["task"])
    slo = SLO[spec["task"]]; sat = saturation(charac(a.model)[0]); period = 1.0 / float(a.cotenant.split(":")[1])
    from scenario_r4 import charac2, profile2
    prof = profile2(charac2(a.model)[0], sat)
    pipe = yieldrt.YieldPipeline(eng, spec, Config("cpu", 1, 2), guard=a.guard, occ={q: prof[q]["g"] for q in prof}, sat=sat)
    def parse(st):
        import re
        d = {k: float(v) for k, v in re.findall(r"([mfqsra])([0-9.]+)", st)}
        margin = d["m"] * 1e-3 if "m" in d else d.get("f", 0.0) * slo
        return st, margin, (int(d["q"]) if "q" in d else None), d.get("s", 0.0), "react" if d.get("r") else "auto" if d.get("a") else "predict"
    settings = [parse(x) for x in a.settings.split(",")]
    tel = Telemetry().start(); rng = np.random.default_rng(0)
    cotenant_probe.clear(); yieldrt.clear_hints()
    p = subprocess.Popen([sys.executable, "cotenant_hint.py", a.cotenant], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        time.sleep(8.0)
        if not pipe.hints.read(): raise RuntimeError("no hint from the co-tenant")
        with open(a.out or f"{R}/dev_yield_{a.model}.jsonl", "a") as f:
            def emit(row):
                f.write(json.dumps(row) + "\n"); f.flush()
                print(row["load"], row["cfg"], row["yield"], "miss %s p99 %s | ct p50 %.2f p99 %.2f miss %.3f | gated %s wait %.2fs forced %s" % (
                    row.get("miss") if row.get("miss") is None else round(row["miss"], 3),
                    row.get("p99") if row.get("p99") is None else round(row["p99"], 1), row["ct_p50"], row["ct_p99"],
                    row["ct_miss"], row.get("gated"), row.get("wait_s") or 0, row.get("forced")), flush=True)
            t0 = time.perf_counter(); time.sleep(a.dur)
            emit(dict(model=a.model, cotenant=a.cotenant, load=None, cfg="alone", **{"yield": None},
                      **ct_stats(cotenant_probe.read(t0, t0 + a.dur), period), **{q: tel.window(a.dur).get(q) for q in FIELDS}))
            for load in map(float, a.loads.split(",")):
                cfgs = cell_configs(a.model, a.cond, load); rate = round(load * sat, 1)
                runs = [(pl, None) for pl in a.placements.split(",") if pl in cfgs] + \
                       [(pl, y) for pl in a.yield_placements.split(",") if pl in cfgs for y in settings]
                for rep in range(a.reps):
                    for pl, y in (runs if rep % 2 == 0 else runs[::-1]):
                        pipe.set_config(cfgs[pl]); pipe.yield_on = y is not None
                        if y: pipe.margin, pipe.qmax, pipe.shift, pipe.mode = y[1], y[2], y[3], y[4]
                        measure(pipe, imgs, rate, slo, 1.0, tel, rng); pipe.reset_stats()
                        t0 = time.perf_counter(); m = measure(pipe, imgs, rate, slo, a.dur, tel, rng)
                        w = tel.window(a.dur); m.update({q: w.get(q) for q in FIELDS})
                        emit(dict(model=a.model, cotenant=a.cotenant, load=load, rate=rate, rep=rep, cfg=cfgs[pl].key(),
                                  placement=pl, **{"yield": y[0] if y else None}, **m, **ct_stats(cotenant_probe.read(t0, t0 + a.dur), period),
                                  **pipe.stats, G_ms=pipe.G(pl) * 1e3, H_ms=pipe.H(pl) * 1e3, L_ms=pipe.L(pl) * 1e3))
    finally:
        os.killpg(p.pid, signal.SIGKILL); p.wait()
        tel.stop(); pipe.stop(); cotenant_probe.clear(); yieldrt.clear_hints()
