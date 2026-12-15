import argparse, json, os, signal, subprocess, sys, time
import numpy as np
import cotenant_probe, fixed_design, yieldrt, yieldrt11
from edgert import Engine, spec_of
from telemetry import Telemetry
from run import load_images, SLO
from charac import measure
from scenario import charac, parse, saturation
from scenario_r4 import charac2, profile2
from yield_cells import MARGIN
from calib_r28 import measure_periodic, measure_be, measure_memhog

ADMITTED7 = (
    "mobilenetv3_small", "efficientnet_lite0", "deit_tiny",
    "yolov8n", "yolo11n", "yolov8s", "yolo11s",
)
CALIB_MODELS = ADMITTED7 + ("yolo11n_seg",)

TIGHT_NEIGH = {
    "lat_t1": "yolo11s_fp16:60",
    "lat_t2": "yolov8n_fp16:100",
    "lat_t3": "yolo11n_fp16:90",
    "lat_t4": "yolo11n_seg_fp16:50",
}
COLOC_FRACS = (0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20)


def calibrate_coloc_rate(model, fixed_key, smoke=False):
    from yield_cells import YP
    from yield_cells6 import yield_config2
    spec = spec_of(model)
    eng = Engine(f"models/{model}_fp16.engine")
    imgs, _ = load_images(spec["task"])
    slo = SLO[spec["task"]]
    rows1, _ = charac(model); sat_1020 = saturation(rows1)
    rows2, _, cells = charac2(model); prof = profile2(rows2, sat_1020)
    g = {p: prof[p]["g"] for p in prof}
    cfg_fix = parse(fixed_key)
    cfg_yld = yield_config2(cells[("lat_gpu", 0.35)], YP[spec["task"]])
    same_cfg = (cfg_fix.key() == cfg_yld.key())
    tel = Telemetry().start()
    rng = np.random.default_rng(2900 + CALIB_MODELS.index(model))
    hints = yieldrt11.Hints11(pll_on=False, j_adapt=False, backend="c", active_gate=True)
    pipe = yieldrt11.YieldPipeline11(eng, spec, cfg_fix, slo=slo, margin=MARGIN * slo, occ=g, sat=sat_1020, hints=hints)
    pipe.yield_on = False; pipe.budget_on = False

    fracs = (0.50, 0.35, 0.25, 0.20) if smoke else COLOC_FRACS
    dur = 3.0 if smoke else 4.5
    warm = 0.8 if smoke else 1.2
    sweep = []
    lam_op = round(fracs[-1] * sat_1020, 1)
    chosen_frac = fracs[-1]

    cotenant_probe.clear(); yieldrt.clear_hints()
    p = subprocess.Popen([sys.executable, "cotenant_hint.py", TIGHT_NEIGH["lat_t1"]],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        time.sleep(4.0 if smoke else 6.0)
        for fr in fracs:
            rate = round(fr * sat_1020, 1)
            pipe.set_config(cfg_fix); pipe.yield_on = False
            measure(pipe, imgs, rate, slo, warm, tel, rng)
            m_fix = measure(pipe, imgs, rate, slo, dur, tel, rng)
            w = tel.window(dur)
            miss_fix = float(m_fix["miss"])
            if same_cfg or miss_fix >= 0.01:
                miss_yld = miss_fix
            else:
                pipe.set_config(cfg_yld); pipe.yield_on = False
                measure(pipe, imgs, rate, slo, warm, tel, rng)
                m_yld = measure(pipe, imgs, rate, slo, dur, tel, rng)
                miss_yld = float(m_yld["miss"])
            rec = dict(frac=fr, rate=rate, miss_fix=round(miss_fix, 5), miss_yld=round(miss_yld, 5),
                       gpu_mhz=w.get("gpu_mhz"), power_w=w.get("power_w"))
            sweep.append(rec)
            print(f"  lam_op {model} frac={fr:.2f} rate={rate} miss_fix={miss_fix:.4f} miss_yld={miss_yld:.4f} gpu={rec['gpu_mhz']}", flush=True)
            if max(miss_fix, miss_yld) < 0.01:
                lam_op = rate; chosen_frac = fr
                break
    finally:
        os.killpg(p.pid, signal.SIGKILL); p.wait()
        tel.stop(); pipe.stop(); cotenant_probe.clear(); yieldrt.clear_hints(); time.sleep(1.0)

    return dict(sat_1020=sat_1020, lam_op=lam_op, frac=chosen_frac, fixed_cfg=fixed_key, yld_cfg=cfg_yld.key(), sweep=sweep)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dur", type=float, default=15.0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--one-model", default=None)
    ap.add_argument("--fixed-cfg", default=None)
    ap.add_argument("--out-tmp", default=None)
    a = ap.parse_args()

    if a.one_model:
        res = calibrate_coloc_rate(a.one_model, a.fixed_cfg, smoke=a.smoke)
        with open(a.out_tmp, "w") as fh:
            json.dump(res, fh)
        sys.exit(0)

    out_path = "results/r29_calib_smoke.json" if a.smoke else "results/r29_calib.json"
    if not a.smoke and os.path.exists(out_path):
        raise SystemExit(f"{out_path} exists; calibration is made once")

    clocks = subprocess.check_output(["bash", "clocks.sh"], text=True).strip()
    fd_all = {m: fixed_design.decide(m)["choice"] for m in CALIB_MODELS}

    dur = 4.0 if a.smoke else a.dur
    warm = 3.5 if a.smoke else 6.0
    specs = {"lat_t1": TIGHT_NEIGH["lat_t1"]} if a.smoke else TIGHT_NEIGH
    neigh = {}
    for name, spec in specs.items():
        r = measure_periodic(spec, dur=dur, warm=warm)
        neigh[name] = dict(
            spec=spec, period_ms=r["period_ms"],
            podgov_alone=r,
            alone=dict(p99=r["p99"], p50=r["p50"], gpu_mhz=r["gpu_mhz"], dmiss_period=r["dmiss_period"]),
        )
        print("neigh", name, spec, "P", r["period_ms"], "p99", r["p99"],
              "dP_alone", r["dmiss_period"], "gpu", r["gpu_mhz"], flush=True)

    models_to_cal = ("yolov8s", "yolo11n") if a.smoke else CALIB_MODELS
    coloc = {}
    for m in models_to_cal:
        tmp = f"/tmp/r29_cal_{m}.json"
        cmd = [sys.executable, "with_ext2.py", "calib_r29.py", "--one-model", m, "--fixed-cfg", fd_all[m], "--out-tmp", tmp]
        if a.smoke:
            cmd.append("--smoke")
        subprocess.check_call(cmd)
        coloc[m] = json.load(open(tmp))
        try:
            os.unlink(tmp)
        except OSError:
            pass

    be = {
        "gpu1": measure_be("gpu", "yolov8n_fp32", dur=3.0 if a.smoke else 8.0),
        "mem_hog": measure_memhog(4, dur=3.0 if a.smoke else 8.0),
    }
    print("be alone:", be, flush=True)

    out = dict(
        written=time.strftime("%F %T %Z"), clocks=clocks,
        fixed_design=fd_all, lam_op=coloc, neigh=neigh, be=be,
    )
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", out_path, flush=True)
