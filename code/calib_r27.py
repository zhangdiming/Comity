import argparse, json, os, signal, subprocess, sys, time
import numpy as np
import cotenant, cotenant_probe, fixed_design, yieldrt
from telemetry import Telemetry

NEIGH_SPECS = {
    "lat_d1": "yolo11n_fp16:60",
    "lat_d2": "yolov8s_fp16:40",
    "lat_h1": "yolo11n_seg_fp16:30",
    "lat_h4": "yolo11s_fp16:60",
}
ALL_MODELS = (
    "mobilenetv3_small", "efficientnet_lite0", "deit_tiny",
    "yolov8n", "yolo11n", "yolo11n_seg",
    "yolov8s", "yolo11s", "yolov8n_seg",
)


def measure_periodic(spec, dur, warm=8.0):
    cotenant_probe.clear(); yieldrt.clear_hints()
    tel = Telemetry().start()
    p = subprocess.Popen([sys.executable, "cotenant_hint.py", spec],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        time.sleep(warm)
        t0 = time.perf_counter(); time.sleep(dur); x = cotenant_probe.read(t0, t0 + dur)
        w = tel.window(dur)
    finally:
        os.killpg(p.pid, signal.SIGKILL); p.wait(); tel.stop(); time.sleep(1.5)
    lat = (x["t_done"] - x["t_rel"])[x["skip"] == 0] * 1e3
    return dict(
        n=int(len(x)), skip=int(x["skip"].sum()),
        p50=round(float(np.percentile(lat, 50)), 3),
        p95=round(float(np.percentile(lat, 95)), 3),
        p99=round(float(np.percentile(lat, 99)), 3),
        max=round(float(lat.max()), 3),
        gpu_load=w.get("gpu_load"), gpu_mhz=w.get("gpu_mhz"), power_w=w.get("power_w"),
    )


def measure_be(kind, arg, dur=15.0, warm=2.0):
    cotenant.clear()
    tel = Telemetry().start()
    p = subprocess.Popen([sys.executable, "cotenant.py", kind, str(arg)],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        time.sleep(warm); time.sleep(dur); w = tel.window(dur)
    finally:
        os.killpg(p.pid, signal.SIGKILL); p.wait(); tel.stop(); cotenant.clear(); time.sleep(1.0)
    return dict(
        ct_gpu_rate=w.get("ct_gpu_rate"), ct_cpu_rate=w.get("ct_cpu_rate"),
        gpu_load=w.get("gpu_load"), gpu_mhz=w.get("gpu_mhz"), power_w=w.get("power_w"),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dur", type=float, default=20.0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    out_path = "results/r27_calib_smoke.json" if a.smoke else "results/r27_calib.json"
    if not a.smoke and os.path.exists(out_path):
        raise SystemExit(f"{out_path} exists; calibration is made once")

    clocks = subprocess.check_output(["bash", "clocks.sh"], text=True).strip()
    fd_old = json.load(open("results/fixed_design_choice.json"))["models"]
    fd_all = {}
    for m in ALL_MODELS:
        d = fixed_design.decide(m)
        if m in fd_old:
            assert d["choice"] == fd_old[m]["choice"], (m, d["choice"], fd_old[m]["choice"])
        fd_all[m] = d["choice"]

    r24_neigh = json.load(open("r24_neigh.json"))
    dur = 4.0 if a.smoke else a.dur
    warm = 4.0 if a.smoke else 8.0
    specs = {"lat_d1": r24_neigh["lat_d1"]["spec"]} if a.smoke else {k: v["spec"] for k, v in r24_neigh.items()}
    neigh = {}
    for name, spec in specs.items():
        r = measure_periodic(spec, dur=dur, warm=warm)


        d15 = r24_neigh[name]["d15_ms"]
        d20 = r24_neigh[name]["d20_ms"]
        neigh[name] = dict(
            spec=spec, podgov_alone=r,
            alone=dict(p99=round(d20 / 2.0, 3), podgov_p99=r["p99"], podgov_p50=r["p50"], podgov_gpu_mhz=r["gpu_mhz"]),
            d15_ms=d15,
            d20_ms=d20,
        )
        print(name, spec, "podgov_alone", r, "frozen_d15", d15, "max_clk_p99", round(d20 / 2.0, 3), flush=True)

    be = {
        "gpu1": measure_be("gpu", "yolov8n_fp32", dur=3.0 if a.smoke else 12.0),
        "cpu4": measure_be("cpu", 4, dur=3.0 if a.smoke else 12.0),
    }
    print("be alone:", be, flush=True)

    out = dict(written=time.strftime("%F %T %Z"), clocks=clocks, fixed_design=fd_all, neigh=neigh, be=be)
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", out_path, flush=True)
