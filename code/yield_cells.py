import argparse, json, os, signal, subprocess, sys, threading, time
import numpy as np
import controllers as C
import cotenant_probe, yieldrt
from edgert import Engine, Config, spec_of
from telemetry import Telemetry
from run import load_images, SLO
from charac import measure
from charac2 import FIELDS
from scenario import charac, saturation
from scenario_r4 import charac2, polite_choice, profile2, LOADS
from yield_probe import ct_stats, FEAS

MODELS = ("yolo11n", "mobilenetv3_small", "efficientnet_lite0", "yolov8n", "yolo11n_seg", "deit_tiny")
HELDOUT = {"lat_h1": ("yolo11n_seg_fp16:30", "charac4", (0.35, 0.6)), "lat_h2": ("efficientnet_lite0_fp16:100", "charac4", (0.6, 0.8)),
           "lat_h3": ("yolo11s_fp16:40", "charac5", (0.35, 0.6)), "lat_h4": ("yolo11s_fp16:60", "charac5", (0.35, 0.6))}
DESIGN = {"lat_gpu": ("yolov8n_fp16:60", "charac3", (0.35,))}
YP = {"det": "gpur", "seg": "gpur", "cls": "gpur"}
MARGIN = 0.1
ARMS = ("typed", "oracle", "yield", "predict", "react", "predict-shift")
MODE = {"yield": "auto", "predict": "predict", "react": "react", "predict-shift": "predict"}


def held_cells(model, src):
    rows = [json.loads(l) for l in open(f"results/{src}_{model}.jsonl")]
    alone = {r["cond"]: r for r in rows if r["cfg"] == "alone"}; cells = {}
    for r in rows:
        if r["cfg"] != "alone": cells.setdefault((r["cond"], r["load"]), {})[r["cfg"]] = r
    return alone, cells


class Policy(threading.Thread):


    def __init__(self, pipe, ycfg, other):
        super().__init__(daemon=True); self.pipe, self.ycfg, self.other = pipe, ycfg, other
        self.n = self.ny = 0; self.done = False

    def run(self):
        while not self.done:
            c = yieldrt.choose(self.pipe, self.ycfg, self.other); self.pipe.set_config(c)
            self.n += 1; self.ny += bool(getattr(c, "yld", False)); time.sleep(0.25)

    def share(self):
        return self.ny / self.n if self.n else None


def yield_config(cell, placement):
    rs = [r for r in cell.values() if r["placement"] == placement]
    ok = [r for r in FEAS(list(cell.values())) if r["placement"] == placement and r.get("ct_p99") is not None]
    b = min(ok, key=lambda r: r["ct_p99"]) if ok else min(rs, key=lambda r: r["miss"])
    return Config(placement, b["workers"], b["depth"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--dur", type=float, default=10.0)
    ap.add_argument("--reps", type=int, default=3); ap.add_argument("--cotenants", default="lat_h1,lat_h2,lat_h3,lat_h4")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    spec = spec_of(a.model); eng = Engine(f"models/{a.model}_fp16.engine"); imgs, _ = load_images(spec["task"])
    slo = SLO[spec["task"]]; rows1, _ = charac(a.model); sat = saturation(rows1)
    rows2, alone_d, cells_d = charac2(a.model); prof = profile2(rows2, sat); g = {p: prof[p]["g"] for p in prof}
    typed = C.ProfilePoliteTyped({k: v for k, v in cells_d.items() if k[0] in C.ProfilePoliteTyped.cond.values()}, sat, g, slo)
    yp = YP[spec["task"]]
    pipe = yieldrt.YieldPipeline(eng, spec, Config("cpu", 1, 2), margin=MARGIN * slo, occ=g, sat=sat)
    tel = Telemetry().start(); rng = np.random.default_rng(MODELS.index(a.model))
    cts = a.cotenants.split(","); k0 = MODELS.index(a.model) % len(cts); cts = cts[k0:] + cts[:k0]
    with open(a.out or f"results/yield_cells_{a.model}.jsonl", "a") as f:
        def emit(row):
            f.write(json.dumps(row) + "\n"); f.flush()
            print(row["cotenant"], row["load"], row["arm"], row["cfg"], "miss %s p99 %s | ct p99 %.2f miss %.3f | gated %s forced %s" % (
                None if row.get("miss") is None else round(row["miss"], 3), None if row.get("p99") is None else round(row["p99"], 1),
                row["ct_p99"], row["ct_miss"], row.get("gated"), row.get("forced")), flush=True)
        for ct in cts:
            spec_ct, src, loads = (HELDOUT | DESIGN)[ct]; period = 1.0 / float(spec_ct.split(":")[1])
            alone_h, cells_h = held_cells(a.model, src)
            cotenant_probe.clear(); yieldrt.clear_hints()
            p = subprocess.Popen([sys.executable, "cotenant_hint.py", spec_ct], stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL, start_new_session=True)
            try:
                time.sleep(8.0)
                if not pipe.hints.read(): raise RuntimeError(f"{ct}: no hint")
                t0 = time.perf_counter(); time.sleep(a.dur); x = cotenant_probe.read(t0, t0 + a.dur)
                if len(x) < 0.8 * a.dur / period: raise RuntimeError(f"{ct}: co-tenant logged {len(x)} releases alone")
                emit(dict(model=a.model, cotenant=ct, load=None, arm="alone", cfg="alone", **ct_stats(x, period),
                          **{q: tel.window(a.dur).get(q) for q in FIELDS}))
                for load in loads:
                    Ld = min(LOADS, key=lambda x: abs(x - load)); rate = round(load * sat, 1)
                    cfg = {"typed": typed.polite[("lat_gpu", Ld)],
                           "oracle": Config(*C._parts(polite_choice(cells_h[(ct, load)], alone_h, ct))),
                           "yield": yield_config(cells_d[("lat_gpu", Ld)], yp)}
                    cfg["predict"] = cfg["react"] = cfg["predict-shift"] = cfg["yield"]
                    for rep in range(a.reps):
                        order = ARMS[rep % len(ARMS):] + ARMS[:rep % len(ARMS)]
                        for arm in order:
                            pipe.set_config(cfg[arm]); pipe.yield_on = arm in MODE
                            pipe.shift = 0.5 if arm == "predict-shift" else 0.0; pipe.mode = MODE.get(arm, "predict")
                            pol = None
                            if arm == "yield": pol = Policy(pipe, cfg["yield"], cfg["typed"]); pol.start()
                            measure(pipe, imgs, rate, slo, 1.0, tel, rng); pipe.reset_stats()
                            if pol: pol.n = pol.ny = 0
                            t0 = time.perf_counter(); m = measure(pipe, imgs, rate, slo, a.dur, tel, rng)
                            if pol: pol.done = True; pol.join(); m["yield_share"] = pol.share()
                            w = tel.window(a.dur); m.update({q: w.get(q) for q in FIELDS}); x = cotenant_probe.read(t0, t0 + a.dur)
                            if len(x) < 0.8 * a.dur / period: raise RuntimeError(f"{ct} {arm}: {len(x)} releases")
                            emit(dict(model=a.model, cotenant=ct, load=load, rate=rate, rep=rep, arm=arm, cfg=cfg[arm].key(),
                                      **m, **ct_stats(x, period), **pipe.stats, G_ms=pipe.G(cfg[arm].placement) * 1e3,
                                      H_ms=pipe.H(cfg[arm].placement) * 1e3, L_ms=pipe.L(cfg[arm].placement) * 1e3))
            finally:
                os.killpg(p.pid, signal.SIGKILL); p.wait(); time.sleep(2.0)
    tel.stop(); pipe.stop(); cotenant_probe.clear(); yieldrt.clear_hints()
