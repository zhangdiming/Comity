import argparse, json, os, signal, subprocess, sys, time
import numpy as np
import cotenant, cotenant_probe, fixed_design, yieldrt, yieldrt11
from edgert import Engine, Config, spec_of
from telemetry import Telemetry
from run import load_images, SLO
from charac import measure
from scenario import charac, parse, saturation
from scenario_r4 import charac2, profile2
from yield_cells import YP, MARGIN

ALL_MODELS = (
    "mobilenetv3_small", "efficientnet_lite0", "deit_tiny",
    "yolov8n", "yolo11n", "yolo11n_seg",
    "yolov8s", "yolo11s", "yolov8n_seg",
)
UNSEEN_NEIGH = {
    "lat_n2": "deit_tiny_fp16:80",
    "lat_n4": "yolov8n_fp32:30",
}
SWEEP_FRACS = (1.00, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50)


def measure_periodic(spec, d15_ms=None, d20_ms=None, dur=20.0, warm=8.0):
    hz = float(spec.split(":")[1])
    period_ms = 1000.0 / hz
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
    skip = x["skip"] != 0
    raw = (x["t_done"] - x["t_rel"]) * 1e3
    lat = raw[~skip]
    res = dict(
        n=int(len(x)), skip=int(skip.sum()), period_ms=round(period_ms, 3),
        p50=round(float(np.percentile(lat, 50)), 3),
        p75=round(float(np.percentile(lat, 75)), 3),
        p95=round(float(np.percentile(lat, 95)), 3),
        p99=round(float(np.percentile(lat, 99)), 3),
        max=round(float(lat.max()), 3),
        dmiss_period=round(float(np.mean(skip | (raw > period_ms))), 5),
        gpu_load=w.get("gpu_load"), gpu_mhz=w.get("gpu_mhz"), power_w=w.get("power_w"),
        j_active_ms=round(float(np.percentile(lat, 50)) * (float(w.get("gpu_mhz") or 1020.0) / 1020.0), 3),
    )
    if d15_ms is not None:
        res["dmiss15"] = round(float(np.mean(skip | (raw > d15_ms))), 5)
    if d20_ms is not None:
        res["dmiss20"] = round(float(np.mean(skip | (raw > d20_ms))), 5)
    return res


def measure_be(kind, arg, dur=10.0, warm=2.0):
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


def read_memhog_gbps():
    try:
        parts = open("/dev/shm/eamemhog").read().strip().split()
        return float(parts[0]), float(parts[1])
    except (OSError, ValueError, IndexError):
        return None, None


def measure_memhog(threads=4, dur=8.0, warm=1.5):
    try:
        os.unlink("/dev/shm/eamemhog")
    except OSError:
        pass
    tel = Telemetry().start()
    p = subprocess.Popen(["./memhog", str(threads)],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    vals = []
    try:
        time.sleep(warm)
        t_end = time.perf_counter() + dur
        last_t = -1.0
        while time.perf_counter() < t_end:
            ts, gbps = read_memhog_gbps()
            if ts is not None and ts != last_t:
                vals.append(gbps); last_t = ts
            time.sleep(0.15)
        w = tel.window(dur)
    finally:
        os.killpg(p.pid, signal.SIGKILL); p.wait(); tel.stop(); time.sleep(1.0)
    return dict(
        gbps_mean=round(float(np.mean(vals)), 3) if vals else None,
        gbps_std=round(float(np.std(vals)), 3) if vals else None,
        n_samples=len(vals),
        gpu_load=w.get("gpu_load"), gpu_mhz=w.get("gpu_mhz"), power_w=w.get("power_w"),
    )


def calibrate_model_dvfs(model, fixed_key, smoke=False):
    spec = spec_of(model)
    eng = Engine(f"models/{model}_fp16.engine")
    imgs, _ = load_images(spec["task"])
    slo = SLO[spec["task"]]
    rows1, _ = charac(model); sat_1020 = saturation(rows1)
    rows2, _, _ = charac2(model); prof = profile2(rows2, sat_1020)
    g = {p: prof[p]["g"] for p in prof}
    cfg = parse(fixed_key)
    tel = Telemetry().start()
    rng = np.random.default_rng(2800 + ALL_MODELS.index(model))
    hints = yieldrt11.Hints11(pll_on=False, j_adapt=False, backend="c", active_gate=True)
    pipe = yieldrt11.YieldPipeline11(eng, spec, cfg, slo=slo, margin=MARGIN * slo, occ=g, sat=sat_1020, hints=hints)
    pipe.yield_on = False; pipe.budget_on = False

    fracs = (1.00, 0.80) if smoke else SWEEP_FRACS
    dur = 3.0 if smoke else 6.0
    warm = 0.8 if smoke else 1.5
    sweep = []
    sat_dvfs = round(fracs[-1] * sat_1020, 1)
    chosen_frac = fracs[-1]
    try:
        for fr in fracs:
            rate = round(fr * sat_1020, 1)
            measure(pipe, imgs, rate, slo, warm, tel, rng)
            m = measure(pipe, imgs, rate, slo, dur, tel, rng)
            w = tel.window(dur)
            rec = dict(frac=fr, rate=rate, miss=round(float(m["miss"]), 5),
                       p95_ms=round(float(m["p95"]), 2) if m.get("p95") else None,
                       gpu_mhz=w.get("gpu_mhz"), power_w=w.get("power_w"))
            sweep.append(rec)
            print(f"  sat_dvfs {model} frac={fr:.2f} rate={rate} miss={rec['miss']:.4f} gpu={rec['gpu_mhz']}", flush=True)
            if m["miss"] < 0.02:
                sat_dvfs = rate; chosen_frac = fr
                break


        gpur_cfg = yieldrt.YConfig("gpur", min(cfg.workers, 3), max(cfg.depth, 2), yld=True)
        pipe.mode = "predict"; pipe.hints.items = []
        pipe.set_config(gpur_cfg)
        pipe.spans.clear(); pipe.Gc.clear(); pipe.Gq.clear()
        rate_iso = round(0.35 * sat_dvfs, 1)
        dur_iso = 2.5 if smoke else 4.5
        measure(pipe, imgs, rate_iso, slo, 1.0 if smoke else 1.5, tel, rng)
        measure(pipe, imgs, rate_iso, slo, dur_iso, tel, rng)
        w_iso = tel.window(dur_iso)
        iso_mhz = float(w_iso.get("gpu_mhz") or 1020.0)
        sp = sorted(pipe.spans.get("gpur", []))
        pipe.yield_on = False; hints.set_active(False)
        g50_ms = round(float(np.percentile(sp, 50) * 1e3), 3) if sp else round(g.get("gpur", 0.005) * 1e3, 3)
        g90_ms = round(float(np.percentile(sp, 90) * 1e3), 3) if sp else round(g.get("gpur", 0.005) * 1e3, 3)
        g95_ms = round(float(np.percentile(sp, 95) * 1e3), 3) if sp else g90_ms
        scale_f = iso_mhz / 1020.0
        g50_act = round(g50_ms * scale_f, 3)
        g90_act = round(g90_ms * scale_f, 3)
    finally:
        tel.stop(); pipe.stop()

    return dict(
        sat_1020=sat_1020, sat_dvfs=sat_dvfs, frac=chosen_frac, fixed_cfg=fixed_key,
        g_occ_ms=round(g.get("gpur", 0.005) * 1e3, 3),
        iso_gpur_n=len(sp), iso_gpur_gpu_mhz=round(iso_mhz, 1),
        iso_gpur_G50_ms=g50_ms, iso_gpur_G90_ms=g90_ms, iso_gpur_G95_ms=g95_ms,
        iso_gpur_G50_active_ms=g50_act, iso_gpur_G90_active_ms=g90_act,
        sweep=sweep,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dur", type=float, default=20.0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--one-model", default=None)
    ap.add_argument("--fixed-cfg", default=None)
    ap.add_argument("--out-tmp", default=None)
    a = ap.parse_args()

    if a.one_model:
        res = calibrate_model_dvfs(a.one_model, a.fixed_cfg, smoke=a.smoke)
        with open(a.out_tmp, "w") as fh:
            json.dump(res, fh)
        sys.exit(0)

    out_path = "results/r28_calib_smoke.json" if a.smoke else "results/r28_calib.json"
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
        d15 = r24_neigh[name]["d15_ms"]
        d20 = r24_neigh[name]["d20_ms"]
        r = measure_periodic(spec, d15_ms=d15, d20_ms=d20, dur=dur, warm=warm)
        neigh[name] = dict(
            spec=spec, podgov_alone=r,
            alone=dict(p99=round(d20 / 2.0, 3), podgov_p99=r["p99"], podgov_p50=r["p50"],
                       podgov_gpu_mhz=r["gpu_mhz"], podgov_dmiss15=r["dmiss15"],
                       podgov_dmiss20=r["dmiss20"], podgov_dmiss_period=r["dmiss_period"]),
            d15_ms=d15, d20_ms=d20, period_ms=r["period_ms"],
        )
        print("neigh", name, spec, "podgov_p99", r["p99"], "dmiss15_alone", r["dmiss15"],
              "dmissP_alone", r["dmiss_period"], "gpu", r["gpu_mhz"], flush=True)

    unseen_neigh = {}
    for name, spec in ({} if a.smoke else UNSEEN_NEIGH).items():
        r = measure_periodic(spec, dur=12.0, warm=6.0)
        unseen_neigh[name] = dict(spec=spec, podgov_alone=r, period_ms=r["period_ms"],
                                  d15_ms=round(1.5 * r["p99"], 3), d20_ms=round(2.0 * r["p99"], 3))
        print("unseen_neigh", name, spec, "p50", r["p50"], "p99", r["p99"], "gpu", r["gpu_mhz"], flush=True)

    models_to_cal = ("mobilenetv3_small", "yolo11n") if a.smoke else ALL_MODELS
    sat_models = {}
    for m in models_to_cal:
        tmp = f"/tmp/r28_cal_{m}.json"
        cmd = [sys.executable, "with_ext2.py", "calib_r28.py", "--one-model", m, "--fixed-cfg", fd_all[m], "--out-tmp", tmp]
        if a.smoke:
            cmd.append("--smoke")
        subprocess.check_call(cmd)
        sat_models[m] = json.load(open(tmp))
        try:
            os.unlink(tmp)
        except OSError:
            pass

    be = {
        "gpu1": measure_be("gpu", "yolov8n_fp32", dur=3.0 if a.smoke else 10.0),
        "gpu_y11": measure_be("gpu", "yolo11n_fp32", dur=3.0 if a.smoke else 10.0),
        "gpu_eff": measure_be("gpu", "efficientnet_lite0_fp32", dur=3.0 if a.smoke else 10.0),
        "cpu4": measure_be("cpu", 4, dur=3.0 if a.smoke else 10.0),
        "mem_hog": measure_memhog(4, dur=3.0 if a.smoke else 8.0),
    }
    print("be alone:", be, flush=True)

    out = dict(
        written=time.strftime("%F %T %Z"), clocks=clocks,
        fixed_design=fd_all, sat_dvfs=sat_models,
        neigh=neigh, unseen_neigh=unseen_neigh, be=be,
    )
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", out_path, flush=True)
