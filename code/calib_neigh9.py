import argparse, json, math, os, signal, subprocess, sys, time
import numpy as np
import cotenant_probe, yieldrt

BUSY = 0.35
NEW = {"lat_d1": "yolo11n_fp16", "lat_d2": "yolov8s_fp16"}
OLD = {"lat_h1": "yolo11n_seg_fp16:30", "lat_h4": "yolo11s_fp16:60"}


def run(spec, dur):
    cotenant_probe.clear(); yieldrt.clear_hints()
    p = subprocess.Popen([sys.executable, "cotenant_hint.py", spec], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
    try:
        time.sleep(8.0); t0 = time.perf_counter(); time.sleep(dur); x = cotenant_probe.read(t0, t0 + dur)
    finally:
        os.killpg(p.pid, signal.SIGKILL); p.wait(); time.sleep(2.0)
    lat = (x["t_done"] - x["t_rel"])[x["skip"] == 0] * 1e3
    return dict(n=int(len(x)), skip=int(x["skip"].sum()), p50=float(np.percentile(lat, 50)),
                p99=float(np.percentile(lat, 99)), max=float(lat.max()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dur", type=float, default=30.0); a = ap.parse_args()
    if os.path.exists("results/r24_neigh_calib.json"): raise SystemExit("results/r24_neigh_calib.json exists")
    out = dict(BUSY=BUSY, written=time.strftime("%F %T %Z"), neigh={})
    for name, eng in NEW.items():
        probe = run(f"{eng}:10", 20.0); hz = 5 * math.floor(BUSY / (probe["p50"] * 1e-3) / 5)
        out["neigh"][name] = dict(probe10=probe, spec=f"{eng}:{hz}"); print(name, probe, "->", hz, "Hz", flush=True)
    for name, spec in OLD.items(): out["neigh"][name] = dict(spec=spec)
    for name, d in out["neigh"].items():
        d["alone"] = r = run(d["spec"], a.dur)
        d["d15_ms"], d["d20_ms"] = round(1.5 * r["p99"], 3), round(2.0 * r["p99"], 3)
        print(name, d["spec"], r, "deadlines", d["d15_ms"], d["d20_ms"], flush=True)
    json.dump(out, open("results/r24_neigh_calib.json", "w"), indent=1)
    json.dump({k: dict(spec=d["spec"], d15_ms=d["d15_ms"], d20_ms=d["d20_ms"]) for k, d in out["neigh"].items()},
              open("r24_neigh.json", "w"), indent=1)
