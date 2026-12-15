import argparse, json, os, signal, subprocess, sys, time
import numpy as np
import cotenant_probe
from edgert import Engine, Pipeline, Config, spec_of
from telemetry import Telemetry
from run import load_images, SLO
from charac import measure
from charac2 import FIELDS
from scenario import charac, saturation

PAIRS = {"yolo11n": (3, 6), "mobilenetv3_small": (3, 6), "efficientnet_lite0": (3, 4), "yolov8n": (3, 6),
         "yolo11n_seg": (3, 6), "deit_tiny": (1, 6)}
COTENANTS = {"lat_gpu": "yolov8n_fp16:60", "lat_h2": "efficientnet_lite0_fp16:100", "lat_h4": "yolo11s_fp16:60"}
ALL = set(range(os.cpu_count())); ISO = 5; SERVICE = ALL - {ISO}


def pin_self(cpus):

    for t in os.listdir("/proc/self/task"):
        try: os.sched_setaffinity(int(t), cpus)
        except OSError: pass


def records(x, t0):
    r = lambda v, n: [None if np.isnan(z) else round(float(z), n) for z in v]
    return dict(t_rel=r(x["t_rel"] - t0, 6), t_wake=r(x["t_wake"] - t0, 6), t_enq=r(x["t_enq"] - t0, 6),
                t_done=r(x["t_done"] - t0, 6), g_s=r(x["g_s"], 4), g_e=r(x["g_e"], 4), skip=[int(z) for z in x["skip"]])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--dur", type=float, default=10.0)
    ap.add_argument("--load", type=float, default=0.6); ap.add_argument("--cotenants", default="lat_gpu,lat_h2,lat_h4")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    spec = spec_of(a.model); eng = Engine(f"models/{a.model}_fp16.engine"); imgs, _ = load_images(spec["task"])
    slo = SLO[spec["task"]]; sat = saturation(charac(a.model)[0]); rate = round(a.load * sat, 1)
    k, d = PAIRS[a.model]; cfgs = [Config("gpur", k, d), Config("gpud", k, d)]
    pipe = Pipeline(eng, spec, Config("cpu", 1, 2)); tel = Telemetry().start(); rng = np.random.default_rng(0)
    def measure_all(f, ct, cond):

        for j, ci in enumerate([None, 0, 1, 1, 0, 0, 1]):
            if ci is None:
                t0 = time.perf_counter(); time.sleep(a.dur); m = {}
            else:
                pipe.set_config(cfgs[ci]); measure(pipe, imgs, rate, slo, 1.0, tel, rng)
                t0 = time.perf_counter(); m = measure(pipe, imgs, rate, slo, a.dur, tel, rng)
            w = tel.window(a.dur); x = cotenant_probe.read(t0, t0 + a.dur)
            if len(x) < 0.8 * a.dur * float(COTENANTS[ct].split(":")[1]):
                raise RuntimeError(f"{ct} {cond}: co-tenant logged {len(x)} releases in {a.dur} s")
            lat = np.where(x["skip"] > 0, np.nan, x["t_done"] - x["t_rel"]) * 1e3
            m.update({q: w.get(q) for q in FIELDS})
            row = dict(model=a.model, cotenant=ct, cpu=cond, rep=j, load=a.load, rate=rate,
                       cfg="alone" if ci is None else cfgs[ci].key(), **m,
                       ct_p99=float(np.nanpercentile(lat, 99)), ct_p50=float(np.nanpercentile(lat, 50)),
                       ct_skip=int(x["skip"].sum()), rec=records(x, t0))
            f.write(json.dumps(row) + "\n"); f.flush()
            print(ct, cond, row["cfg"], "miss %s | ct p50 %.2f p99 %.2f skip %d" % (
                "-" if m.get("miss") is None else round(m["miss"], 3), row["ct_p50"], row["ct_p99"], row["ct_skip"]), flush=True)

    with open(a.out or f"results/mech_{a.model}.jsonl", "a") as f:
        for i, ct in enumerate(a.cotenants.split(",")):
            for cond in (("shared", "isolated") if i % 2 == 0 else ("isolated", "shared")):
                pin_self(SERVICE if cond == "isolated" else ALL); cotenant_probe.clear()
                p = subprocess.Popen([sys.executable, "cotenant_probe.py", COTENANTS[ct]] + ([str(ISO)] if cond == "isolated" else []),
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
                try:
                    time.sleep(8.0)
                    measure_all(f, ct, cond)
                finally:
                    os.killpg(p.pid, signal.SIGKILL); p.wait()
                time.sleep(2.0)
    pin_self(ALL); cotenant_probe.clear(); tel.stop(); pipe.stop()
