import argparse, json, os, signal, subprocess, sys, threading, time
import numpy as np
import yieldrt11
from edgert import Engine, Config, spec_of
from telemetry import Telemetry
from run import load_images, SLO
from charac import measure
from yield_cells import MARGIN
from calib_r28 import read_memhog_gbps

CORE6 = ("mobilenetv3_small", "efficientnet_lite0", "deit_tiny", "yolov8n", "yolo11n", "yolo11n_seg")


def run_dram_matched(calib, smoke=False, only_model=None):
    blocks = 1 if smoke else 4
    dur = 3.0 if smoke else 4.5
    warm = 0.8 if smoke else 1.0
    models = (only_model,) if only_model else (("yolo11n",) if smoke else CORE6)
    out_path = "results/smoke_r29_dram.jsonl" if smoke else "results/r29_dram_matched.jsonl"
    alone_gbps = calib["be"]["mem_hog"]["gbps_mean"]
    rng = np.random.default_rng(2950 + (CORE6.index(only_model) if only_model in CORE6 else 0))

    with open(out_path, "a") as fh:
        for m in models:
            spec = spec_of(m); eng = Engine(f"models/{m}_fp16.engine"); imgs, _ = load_images(spec["task"])
            slo = SLO[spec["task"]]; lam_op = float(calib["lam_op"][m]["lam_op"])

            rate = round(0.25 * lam_op, 1)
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
                            samples = []; stop_s = [False]
                            def _poll_bw():
                                last_t = -1.0
                                while not stop_s[0]:
                                    ts, gb = read_memhog_gbps()
                                    if ts is not None and ts != last_t and ts >= t0:
                                        samples.append(gb); last_t = ts
                                    time.sleep(0.12)
                            th = threading.Thread(target=_poll_bw, daemon=True); th.start()
                            res = measure(pipe, imgs, rate, slo, dur, tel, rng)
                            stop_s[0] = True; th.join()
                            w = tel.window(dur)
                            gb_mean = round(float(np.mean(samples)), 3) if samples else None
                            row = dict(
                                part="dram_matched", model=m, rate=rate, lam_op=lam_op, block=blk, pos=pos,
                                placement=pl, cfg=cfg.key(),
                                miss=round(float(res["miss"]), 5),
                                thr=round(float(res["thr"]), 2) if res.get("thr") else None,
                                p99_ms=round(float(res["p99"]), 2) if res.get("p99") else None,
                                mem_gbps=gb_mean,
                                mem_rel=round(gb_mean / alone_gbps, 5) if (gb_mean and alone_gbps) else None,
                                gpu_load=w.get("gpu_load"), gpu_mhz=w.get("gpu_mhz"),
                                power_w=w.get("power_w"), p_soc_w=w.get("p_soc_w"),
                            )
                            fh.write(json.dumps(row) + "\n"); fh.flush()
                            print("dram_r29", m, blk, pl, "rate", rate, "thr", row["thr"],
                                  "gbps", gb_mean, "miss", row["miss"], "p_soc", row["p_soc_w"], flush=True)
                finally:
                    os.killpg(p.pid, signal.SIGKILL); p.wait(); time.sleep(1.0)
            finally:
                tel.stop(); pipe.stop()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--calib", default="results/r29_calib.json")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    calib_file = "results/r29_calib_smoke.json" if (a.smoke and os.path.exists("results/r29_calib_smoke.json")) else a.calib
    calib = json.load(open(calib_file))

    if a.model is None and not a.smoke:
        out_p = "results/r29_dram_matched.jsonl"
        if os.path.exists(out_p):
            os.unlink(out_p)
        for m in CORE6:
            subprocess.check_call([sys.executable, "with_ext2.py", "dram_r29.py", "--model", m, "--calib", a.calib])
        sys.exit(0)

    run_dram_matched(calib, smoke=a.smoke, only_model=a.model)
