import argparse, json, os, signal, subprocess, sys, time
import numpy as np
import cotenant_probe, fixed_design, yieldrt, yieldrt11
from edgert import Engine, spec_of
from telemetry import Telemetry
from run import load_images, SLO
from charac import measure
from scenario import charac, parse, saturation
from scenario_r4 import charac2, profile2, LOADS
from yield_cells import MARGIN, YP
from yield_cells6 import yield_config2
from calib_r28 import measure_periodic, measure_be

ALL9 = (
    "mobilenetv3_small", "efficientnet_lite0", "deit_tiny",
    "yolov8n", "yolo11n", "yolo11n_seg", "yolov8n_seg",
    "yolov8s", "yolo11s",
)
TIGHT_NEIGH = {
    "lat_t1": "yolo11s_fp16:60",
    "lat_t2": "yolov8n_fp16:100",
    "lat_t3": "yolo11n_fp16:90",
    "lat_t4": "yolo11n_seg_fp16:50",
}
COLOC_FRACS = (0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20)
HEADROOM_THRESH = 0.005


def load_bucket(rate, sat_dvfs):
    for L in LOADS:
        if rate <= L * sat_dvfs * 1.1:
            return L
    return LOADS[-1]


def calibrate_model_admission(model, fixed_key, sat_dvfs, smoke=False):
    spec = spec_of(model)
    eng = Engine(f"models/{model}_fp16.engine")
    imgs, _ = load_images(spec["task"])
    slo = SLO[spec["task"]]
    rows1, _ = charac(model); sat_1020 = saturation(rows1)
    rows2, _, cells = charac2(model); prof = profile2(rows2, sat_1020)
    g = {p: prof[p]["g"] for p in prof}
    cfg_fix = parse(fixed_key)
    ytable = {L: yield_config2(cells[("lat_gpu", L)], YP[spec["task"]]) for L in LOADS}

    tel = Telemetry().start()
    rng = np.random.default_rng(3000 + ALL9.index(model))
    hints = yieldrt11.Hints11(pll_on=False, j_adapt=False, backend="c", active_gate=True)
    pipe = yieldrt11.YieldPipeline11(eng, spec, cfg_fix, slo=slo, margin=MARGIN * slo, occ=g, sat=sat_dvfs, hints=hints)
    pipe.yield_on = False; pipe.budget_on = False

    fracs = (0.50, 0.35, 0.20) if smoke else COLOC_FRACS
    dur = 3.0 if smoke else 6.0
    warm = 0.8 if smoke else 1.5
    sweep = []
    lam_op_fix = None
    frac_fix = None
    lam_op_both = None
    frac_both = None

    cotenant_probe.clear(); yieldrt.clear_hints()
    p = subprocess.Popen([sys.executable, "cotenant_hint.py", TIGHT_NEIGH["lat_t1"]],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        time.sleep(4.0 if smoke else 6.0)
        for fr in fracs:
            rate = round(fr * sat_1020, 1)
            L_act = load_bucket(rate, sat_dvfs)
            cfg_yld = ytable[L_act]
            same_cfg = (cfg_fix.key() == cfg_yld.key())

            pipe.set_config(cfg_fix); pipe.yield_on = False
            measure(pipe, imgs, rate, slo, warm, tel, rng)
            m_fix = measure(pipe, imgs, rate, slo, dur, tel, rng)
            w = tel.window(dur)
            miss_fix = float(m_fix["miss"])

            if same_cfg:
                miss_yld = miss_fix
            elif miss_fix >= HEADROOM_THRESH and lam_op_fix is None:

                miss_yld = None
            else:
                pipe.set_config(cfg_yld); pipe.yield_on = False
                measure(pipe, imgs, rate, slo, warm, tel, rng)
                m_yld = measure(pipe, imgs, rate, slo, dur, tel, rng)
                miss_yld = float(m_yld["miss"])

                rate85 = round(0.85 * rate, 1)
                L85 = load_bucket(rate85, sat_dvfs)
                cfg_yld85 = ytable[L85]
                if miss_yld < HEADROOM_THRESH and cfg_yld85.key() != cfg_yld.key():
                    pipe.set_config(cfg_yld85); pipe.yield_on = False
                    measure(pipe, imgs, rate85, slo, warm, tel, rng)
                    m_yld85 = measure(pipe, imgs, rate85, slo, dur, tel, rng)
                    miss_yld = max(miss_yld, float(m_yld85["miss"]))

            rec = dict(
                frac=fr, rate=rate, load_bucket=L_act, yld_cfg=cfg_yld.key(),
                miss_fix=round(miss_fix, 5),
                miss_yld=None if miss_yld is None else round(miss_yld, 5),
                gpu_mhz=w.get("gpu_mhz"), power_w=w.get("power_w"),
            )
            sweep.append(rec)
            print(f"  admit {model} frac={fr:.2f} rate={rate} L={L_act} ycfg={cfg_yld.key()} "
                  f"miss_fix={miss_fix:.4f} miss_yld={miss_yld} gpu={rec['gpu_mhz']}", flush=True)

            if lam_op_fix is None and miss_fix < HEADROOM_THRESH:
                lam_op_fix = rate; frac_fix = fr
            if miss_yld is not None and max(miss_fix, miss_yld) < HEADROOM_THRESH:
                lam_op_both = rate; frac_both = fr
                break
    finally:
        os.killpg(p.pid, signal.SIGKILL); p.wait()
        tel.stop(); pipe.stop(); cotenant_probe.clear(); yieldrt.clear_hints(); time.sleep(1.0)

    admit = lam_op_both is not None
    lam_op = lam_op_both if admit else (lam_op_fix if lam_op_fix is not None else round(fracs[-1] * sat_1020, 1))
    chosen_frac = frac_both if admit else (frac_fix if frac_fix is not None else fracs[-1])
    return dict(
        sat_1020=sat_1020, sat_dvfs=sat_dvfs,
        admit_yielding=admit,
        lam_op=lam_op, frac=chosen_frac,
        lam_op_fix=lam_op_fix, frac_fix=frac_fix,
        lam_op_both=lam_op_both, frac_both=frac_both,
        fixed_cfg=fixed_key,
        ytable={str(k): v.key() for k, v in ytable.items()},
        sweep=sweep,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dur", type=float, default=15.0)
    ap.add_argument("--r28-calib", default="results/r28_calib.json")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--one-model", default=None)
    ap.add_argument("--fixed-cfg", default=None)
    ap.add_argument("--sat-dvfs", type=float, default=None)
    ap.add_argument("--out-tmp", default=None)
    a = ap.parse_args()

    if a.one_model:
        res = calibrate_model_admission(a.one_model, a.fixed_cfg, a.sat_dvfs, smoke=a.smoke)
        with open(a.out_tmp, "w") as fh:
            json.dump(res, fh)
        sys.exit(0)

    out_path = "results/r30_calib_smoke.json" if a.smoke else "results/r30_calib.json"
    if not a.smoke and os.path.exists(out_path):
        raise SystemExit(f"{out_path} exists; calibration is made once")

    clocks = subprocess.check_output(["bash", "clocks.sh"], text=True).strip()
    r28_cal = json.load(open(a.r28_calib))
    fd_all = {m: fixed_design.decide(m)["choice"] for m in ALL9}
    sat_dvfs_all = {m: float(r28_cal["sat_dvfs"][m]["sat_dvfs"]) for m in ALL9}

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

    models_to_cal = ("yolov8n", "yolov8s") if a.smoke else ALL9
    admission = {}
    for m in models_to_cal:
        tmp = f"/tmp/r30_cal_{m}.json"
        cmd = [
            sys.executable, "with_ext2.py", "calib_r30.py",
            "--one-model", m, "--fixed-cfg", fd_all[m],
            "--sat-dvfs", str(sat_dvfs_all[m]), "--out-tmp", tmp,
        ]
        if a.smoke:
            cmd.append("--smoke")
        subprocess.check_call(cmd)
        admission[m] = json.load(open(tmp))
        try:
            os.unlink(tmp)
        except OSError:
            pass

    be = {"gpu1": measure_be("gpu", "yolov8n_fp32", dur=3.0 if a.smoke else 8.0)}
    print("be alone:", be, flush=True)

    admitted = [m for m in models_to_cal if admission[m]["admit_yielding"]]
    refused = [m for m in models_to_cal if not admission[m]["admit_yielding"]]
    print("PROSPECTIVE ADMISSION -> admitted:", admitted, "refused:", refused, flush=True)

    out = dict(
        written=time.strftime("%F %T %Z"), clocks=clocks,
        headroom_thresh=HEADROOM_THRESH,
        fixed_design=fd_all, admission=admission,
        admitted_models=admitted, refused_models=refused,
        neigh=neigh, be=be,
    )
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", out_path, flush=True)
