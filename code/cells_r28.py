import argparse, json, os, signal, subprocess, sys, time
import numpy as np
import controllers as C
import cotenant, cotenant_probe, yieldrt, yieldrt11
from edgert import Engine, Config, spec_of
from telemetry import Telemetry
from run import load_images, SLO
from charac import measure
from charac2 import FIELDS
from scenario import charac, parse, saturation
from scenario_r4 import charac2, profile2, LOADS
from yield_probe import ct_stats
from yield_cells import YP, MARGIN, Policy
from yield_cells6 import yield_config2
from yield_cells9 import dl_stats
from calib_r28 import read_memhog_gbps

CORE6 = ("mobilenetv3_small", "efficientnet_lite0", "deit_tiny", "yolov8n", "yolo11n", "yolo11n_seg")


PRED_CELLS = [
    ("deit_tiny", "lat_n4", 0.35),
    ("deit_tiny", "lat_d2", 0.35),
    ("mobilenetv3_small", "lat_n4", 0.35),
    ("efficientnet_lite0", "lat_n2", 0.35),
    ("yolov8n", "lat_n4", 0.35),
    ("yolo11n", "lat_d2", 0.35),
    ("yolov8s", "lat_n4", 0.35),
    ("yolov8n", "lat_n2", 0.35),
    ("yolo11n", "lat_h4", 0.60),
    ("yolo11n_seg", "lat_d1", 0.35),
    ("yolo11n_seg", "lat_h4", 0.60),
    ("yolov8n_seg", "lat_d1", 0.35),
]


def run_be_gen(calib, smoke=False, only_model=None):
    frozen = json.load(open("results/r21b_frozen.json"))["be32"]
    engines = [("gpu_y11", "yolo11n_fp32")] if smoke else [("gpu_y11", "yolo11n_fp32"), ("gpu_eff", "efficientnet_lite0_fp32")]
    blocks = 1 if smoke else 3
    dur = 3.0 if smoke else 5.0
    warm = 0.8 if smoke else 1.2
    out_path = "results/smoke_r28_be_gen.jsonl" if smoke else "results/r28_be_gen_cells.jsonl"
    models = (only_model,) if only_model else (("yolo11n",) if smoke else CORE6)
    rng = np.random.default_rng(2810 + (CORE6.index(only_model) if only_model in CORE6 else 0))

    with open(out_path, "a") as fh:
        for m in models:
            if m not in frozen:
                continue
            spec = spec_of(m); eng = Engine(f"models/{m}_fp16.engine"); imgs, _ = load_images(spec["task"])
            slo = SLO[spec["task"]]; sat = float(calib["sat_dvfs"][m]["sat_dvfs"])
            tel = Telemetry().start()
            pipe = yieldrt11.YieldPipeline11(eng, spec, Config("cpu", 1, 2), slo=slo, margin=MARGIN * slo,
                                             hints=yieldrt11.Hints11(pll_on=False, j_adapt=False, backend="c"))
            pipe.yield_on = False; pipe.budget_on = False
            try:
                loads = list(frozen[m].keys())[:1] if smoke else sorted(frozen[m].keys(), key=float)
                for be_key, be_eng in engines:
                    alone_rate = calib["be"][be_key]["ct_gpu_rate"]
                    cotenant.clear()
                    p = subprocess.Popen([sys.executable, "cotenant.py", "gpu", be_eng],
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
                    try:
                        time.sleep(3.0)
                        for L_s in loads:
                            pair = frozen[m][L_s]["S1"]
                            L = float(L_s); rate = round(L * sat, 1)
                            for blk in range(blocks):
                                order = ["gpur", "gpud"] if rng.random() < 0.5 else ["gpud", "gpur"]
                                for pos, pl in enumerate(order):
                                    cfg = parse(pair[pl])
                                    pipe.set_config(cfg); pipe.yield_on = False
                                    measure(pipe, imgs, rate, slo, warm, tel, rng)
                                    res = measure(pipe, imgs, rate, slo, dur, tel, rng)
                                    w = tel.window(dur)
                                    ct_rate = w.get("ct_gpu_rate")
                                    row = dict(
                                        part="be_gen", model=m, be_engine=be_eng, be_key=be_key,
                                        load=L, rate=rate, block=blk, pos=pos, placement=pl, cfg=cfg.key(),
                                        miss=round(float(res["miss"]), 5),
                                        ct_gpu_rate=ct_rate,
                                        ct_gpu_rel=round(ct_rate / alone_rate, 5) if (ct_rate and alone_rate) else None,
                                        gpu_mhz=w.get("gpu_mhz"), power_w=w.get("power_w"),
                                    )
                                    fh.write(json.dumps(row) + "\n"); fh.flush()
                                    print("be_gen", m, be_eng, L, blk, pl, cfg.key(),
                                          "miss", row["miss"], "rel", row["ct_gpu_rel"], flush=True)
                    finally:
                        os.killpg(p.pid, signal.SIGKILL); p.wait(); cotenant.clear(); time.sleep(1.5)
            finally:
                tel.stop(); pipe.stop()


def run_pred_rule(calib, smoke=False, only_model=None):
    all_neigh = {}
    for k, v in calib["neigh"].items():
        all_neigh[k] = dict(spec=v["spec"], period_ms=v["period_ms"],
                            j_alone_ms=v["podgov_alone"]["p50"],
                            j_active_ms=v["podgov_alone"]["j_active_ms"],
                            p99_alone_ms=v["alone"]["p99"],
                            d15_ms=v["d15_ms"], d20_ms=v["d20_ms"])
    for k, v in calib.get("unseen_neigh", {}).items():
        all_neigh[k] = dict(spec=v["spec"], period_ms=v["period_ms"],
                            j_alone_ms=v["podgov_alone"]["p50"],
                            j_active_ms=v["podgov_alone"]["j_active_ms"],
                            p99_alone_ms=v["podgov_alone"]["p99"],
                            d15_ms=v["d15_ms"], d20_ms=v["d20_ms"])

    cells_list = [("yolo11n", "lat_d1", 0.35)] if smoke else PRED_CELLS
    if only_model:
        cells_list = [c for c in cells_list if c[0] == only_model]
    reps = 1 if smoke else 2
    dur = 4.0 if smoke else 7.5
    warm = 0.6 if smoke else 1.0
    out_path = "results/smoke_r28_pred_rule.jsonl" if smoke else "results/r28_pred_rule_cells.jsonl"
    gamma_ms = 0.5


    by_model = {}
    for m, ct, L in cells_list:
        by_model.setdefault(m, []).append((ct, L))

    model_order = list(dict.fromkeys(m for m, _, _ in PRED_CELLS))
    rng = np.random.default_rng(2820 + (model_order.index(only_model) if only_model in model_order else 0))
    with open(out_path, "a") as fh:
        for m, items in by_model.items():
            spec = spec_of(m); eng = Engine(f"models/{m}_fp16.engine"); imgs, _ = load_images(spec["task"])
            slo = SLO[spec["task"]]; rows1, _ = charac(m); sat_1020 = saturation(rows1)
            sat_dvfs = float(calib["sat_dvfs"][m]["sat_dvfs"])
            rows2, _, cells_d = charac2(m); prof = profile2(rows2, sat_1020); g = {p: prof[p]["g"] for p in prof}
            typed = C.ProfilePoliteTyped({k: v for k, v in cells_d.items() if k[0] in C.ProfilePoliteTyped.cond.values()}, sat_1020, g, slo)
            yp = YP[spec["task"]]
            iso_g50 = calib["sat_dvfs"][m]["iso_gpur_G50_active_ms"]
            iso_g90 = calib["sat_dvfs"][m]["iso_gpur_G90_active_ms"]
            g_occ_ms = calib["sat_dvfs"][m]["g_occ_ms"]

            hints = yieldrt11.Hints11(pll_on=False, j_adapt=True, backend="c", active_gate=True)
            pipe = yieldrt11.YieldPipeline11(eng, spec, Config("cpu", 1, 2), slo=slo, margin=MARGIN * slo,
                                             occ=g, sat=sat_dvfs, hints=hints)
            tel = Telemetry().start()
            try:
                for ct, load in items:
                    ni = all_neigh[ct]
                    spec_ct = ni["spec"]
                    P_ms = ni["period_ms"]; J_ms = ni["j_active_ms"]
                    gap_ms = max(0.5, P_ms - J_ms)
                    rate = round(load * sat_dvfs, 1)
                    eta_tail = (iso_g90 + 2.0 * gamma_ms) / gap_ms
                    free_frac = max(0.05, 1.0 - (J_ms + 2.0 * gamma_ms + iso_g50 / 2.0) / P_ms)
                    rho_eff = (rate * g_occ_ms * 1e-3) / free_frac
                    pred_benefit = bool(eta_tail < 0.70 and rho_eff <= 0.65)

                    dls = {"1.5": ni["d15_ms"], "2": ni["d20_ms"], "P": P_ms}
                    period = P_ms * 1e-3
                    Ld = min(LOADS, key=lambda v: abs(v - load))
                    c_typ = typed.polite[("lat_gpu", Ld)]
                    c_yld = yield_config2(cells_d[("lat_gpu", Ld)], yp)

                    cotenant_probe.clear(); yieldrt.clear_hints()
                    p = subprocess.Popen([sys.executable, "cotenant_hint.py", spec_ct],
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
                    try:
                        time.sleep(4.5 if smoke else 7.0)
                        if not pipe.hints.read():
                            raise RuntimeError(f"{ct}: no hint")
                        for rep in range(reps):
                            order = ["typed", "yield11"] if rep % 2 == 0 else ["yield11", "typed"]
                            for pos, arm in enumerate(order):
                                yl = arm == "yield11"
                                c = c_yld if yl else c_typ
                                pipe.qmargin = yl; pipe.mode = "auto"; pipe.shift = 0.0; pipe.nowait = False
                                pipe.fix_c = True; pipe.budget_on = yl; pipe.g_quantile = 0.50
                                hints.j_adapt = yl; hints.pll_on = yl
                                hints.reset_pll(); pipe.hints.items = pipe.hints.read(); pipe.reset_budget()
                                pipe.set_config(c); pipe.yield_on = yl; hints.set_active(yl)
                                pol = Policy(pipe, c_yld, c_typ) if yl else None
                                if pol:
                                    pol.start()
                                measure(pipe, imgs, rate, slo, warm, tel, rng); pipe.reset_stats()
                                if pol:
                                    pol.n = pol.ny = 0
                                t0 = time.perf_counter(); res = measure(pipe, imgs, rate, slo, dur, tel, rng); t1 = time.perf_counter()
                                if pol:
                                    pol.done = True; pol.join(); res["yield_share"] = pol.share()
                                w = tel.window(dur); res.update({q: w.get(q) for q in FIELDS})
                                x = cotenant_probe.read(t0, t0 + dur)
                                row = dict(
                                    part="pred_rule", model=m, cotenant=ct, load=load, rate=rate, rep=rep, pos=pos,
                                    arm=arm, cfg=c.key(),
                                    eta_tail=round(eta_tail, 4), rho_eff=round(rho_eff, 4), pred_benefit=pred_benefit,
                                    iso_g50_ms=iso_g50, iso_g90_ms=iso_g90, P_ms=P_ms, J_alone_ms=J_ms,
                                    **res, **ct_stats(x, period), **dl_stats(x, dls), **pipe.stats,
                                    **pipe.budget_stats(t0, t1),
                                )
                                fh.write(json.dumps(row) + "\n"); fh.flush()
                                print("pred_rule", m, ct, load, arm, f"eta={eta_tail:.2f} rho={rho_eff:.2f} pred={pred_benefit}",
                                      f"p99={row['ct_p99']:.2f} d15={row['ct_dmiss1.5']:.3f} miss={row['miss']:.4f}", flush=True)
                                pipe.yield_on = False; hints.set_active(False); pipe.budget_on = False; pipe.reset_budget()
                    finally:
                        os.killpg(p.pid, signal.SIGKILL); p.wait(); time.sleep(1.5)
            finally:
                tel.stop(); pipe.stop(); cotenant_probe.clear(); yieldrt.clear_hints()


def run_dram_hog(calib, smoke=False, only_model=None):
    blocks = 1 if smoke else 4
    dur = 3.0 if smoke else 5.0
    warm = 0.8 if smoke else 1.2
    models = (only_model,) if only_model else (("yolo11n",) if smoke else CORE6)
    out_path = "results/smoke_r28_dram_hog.jsonl" if smoke else "results/r28_dram_hog_cells.jsonl"
    alone_gbps = calib["be"]["mem_hog"]["gbps_mean"]
    rng = np.random.default_rng(2830 + (CORE6.index(only_model) if only_model in CORE6 else 0))

    with open(out_path, "a") as fh:
        for m in models:
            spec = spec_of(m); eng = Engine(f"models/{m}_fp16.engine"); imgs, _ = load_images(spec["task"])
            slo = SLO[spec["task"]]; sat = float(calib["sat_dvfs"][m]["sat_dvfs"])
            rate = round(0.60 * sat, 1)
            tel = Telemetry().start()
            pipe = yieldrt11.YieldPipeline11(eng, spec, Config("cpu", 1, 2), slo=slo, margin=MARGIN * slo,
                                             hints=yieldrt11.Hints11(pll_on=False, j_adapt=False, backend="c"))
            pipe.yield_on = False; pipe.budget_on = False
            try:
                try:
                    os.unlink("/dev/shm/eamemhog")
                except OSError:
                    pass
                p = subprocess.Popen(["./memhog", "4"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
                try:
                    time.sleep(1.5)

                    for blk in range(blocks):
                        order = ["gpur", "gpud"] if rng.random() < 0.5 else ["gpud", "gpur"]
                        for pos, pl in enumerate(order):
                            cfg = Config(pl, 3, 4)
                            pipe.set_config(cfg); pipe.yield_on = False
                            measure(pipe, imgs, rate, slo, warm, tel, rng)
                            t0 = time.perf_counter()

                            samples = []
                            stop_s = [False]
                            def _poll_bw():
                                last_t = -1.0
                                while not stop_s[0]:
                                    ts, gb = read_memhog_gbps()
                                    if ts is not None and ts != last_t and ts >= t0:
                                        samples.append(gb); last_t = ts
                                    time.sleep(0.12)
                            import threading
                            th = threading.Thread(target=_poll_bw, daemon=True); th.start()
                            res = measure(pipe, imgs, rate, slo, dur, tel, rng)
                            stop_s[0] = True; th.join()
                            w = tel.window(dur)
                            gb_mean = round(float(np.mean(samples)), 3) if samples else None
                            row = dict(
                                part="dram_hog", model=m, load=0.60, rate=rate, block=blk, pos=pos,
                                placement=pl, cfg=cfg.key(), miss=round(float(res["miss"]), 5),
                                p99_ms=round(float(res["p99"]), 2) if res.get("p99") else None,
                                mem_gbps=gb_mean,
                                mem_rel=round(gb_mean / alone_gbps, 5) if (gb_mean and alone_gbps) else None,
                                gpu_load=w.get("gpu_load"), gpu_mhz=w.get("gpu_mhz"), power_w=w.get("power_w"),
                            )
                            fh.write(json.dumps(row) + "\n"); fh.flush()
                            print("dram_hog", m, blk, pl, "gbps", gb_mean, "rel", row["mem_rel"], "miss", row["miss"], flush=True)
                finally:
                    os.killpg(p.pid, signal.SIGKILL); p.wait(); time.sleep(1.0)
            finally:
                tel.stop(); pipe.stop()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("be_gen", "pred_rule", "dram_hog"))
    ap.add_argument("--model", default=None)
    ap.add_argument("--calib", default="results/r28_calib.json")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    calib_file = "results/r28_calib_smoke.json" if (a.smoke and os.path.exists("results/r28_calib_smoke.json")) else a.calib
    calib = json.load(open(calib_file))

    if a.model is None and not a.smoke:

        out_map = {"be_gen": "results/r28_be_gen_cells.jsonl",
                   "pred_rule": "results/r28_pred_rule_cells.jsonl",
                   "dram_hog": "results/r28_dram_hog_cells.jsonl"}
        if os.path.exists(out_map[a.part]):
            os.unlink(out_map[a.part])
        if a.part in ("be_gen", "dram_hog"):
            ms = list(CORE6)
        else:
            ms = list(dict.fromkeys(m for m, _, _ in PRED_CELLS))
        for m in ms:
            subprocess.check_call([sys.executable, "with_ext2.py", "cells_r28.py", "--part", a.part,
                                   "--model", m, "--calib", a.calib])
        sys.exit(0)

    if a.part == "be_gen":
        run_be_gen(calib, smoke=a.smoke, only_model=a.model)
    elif a.part == "pred_rule":
        run_pred_rule(calib, smoke=a.smoke, only_model=a.model)
    elif a.part == "dram_hog":
        run_dram_hog(calib, smoke=a.smoke, only_model=a.model)
