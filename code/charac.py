import argparse, json, os, threading, time
import numpy as np
from edgert import Engine, Pipeline, Request, Config, spec_of, PLACEMENTS
from telemetry import Telemetry
from run import Stressors, load_images, SLO

CONDITIONS = {"nominal": {}, "cpu4": {"cpu": 4}, "gpu1": {"gpu": 1}, "mem3": {"mem": 3}, "cpu4gpu1": {"cpu": 4, "gpu": 1}}
EXTRA = ("p_cpu_gpu_cv_w", "p_soc_w", "temp_cpu", "temp_gpu", "temp_soc", "gpu_mhz", "mem_used_mb", "rss_mb",
         "fan_pwm", "fan_rpm", "throttle", "clk_cap")
RATES = {"cls": [60, 150, 300], "det": [20, 40, 70, 100], "seg": [15, 30, 50, 70]}


def measure(pipe, imgs, rate, slo, dur, tel, rng):
    done, lock = [], threading.Lock()
    pipe.on_done = lambda r: (lock.acquire(), done.append(r), lock.release())
    t0 = time.perf_counter(); nxt = t0; i = 0
    while time.perf_counter() - t0 < dur:
        now = time.perf_counter()
        if now >= nxt:
            pipe.submit(Request(i, 0, imgs[i % len(imgs)], now, now + slo)); i += 1; nxt += rng.exponential(1 / rate)
        else:
            time.sleep(nxt - now)
    t_end = time.perf_counter()
    while pipe.queue_len() or pipe.inflight: time.sleep(0.01)
    time.sleep(0.05)
    w = tel.window(dur)
    with lock: rs = list(done)
    ok = np.array([r.t["end"] - r.t_arrive for r in rs if not r.dropped])
    rs_ok = [r for r in rs if not r.dropped]
    return dict(sent=i, done=len(rs), p50=float(np.percentile(ok, 50) * 1e3) if len(ok) else None,
                p95=float(np.percentile(ok, 95) * 1e3) if len(ok) else None,
                p99=float(np.percentile(ok, 99) * 1e3) if len(ok) else None,
                miss=float(sum(1 for r in rs if r.dropped or r.t["end"] - r.t_arrive > slo) / max(len(rs), 1)),
                thr=float(len(ok) / (t_end - t0)),
                w=float(np.mean([r.t["launch"] - r.t["start"] for r in rs_ok])) if rs_ok else None,
                l=float(np.mean([r.t["end"] - r.t["start"] for r in rs_ok])) if rs_ok else None,
                power=w.get("power_w"), cpu_own=w.get("cpu_own"), cpu_other=w.get("cpu_other"),
                gpu_load=w.get("gpu_load"), mem_avail_mb=w.get("mem_avail_mb"), cpu_mhz=w.get("cpu_mhz"),
                temp_c=w.get("temp_c"), **{k: w.get(k) for k in EXTRA})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--dur", type=float, default=5.0)
    ap.add_argument("--conditions", default=",".join(CONDITIONS)); ap.add_argument("--rates", default=None)
    ap.add_argument("--workers", default="1,2,3,4,5"); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    spec = spec_of(a.model); eng = Engine(f"models/{a.model}_fp16.engine"); imgs, _ = load_images(spec["task"])
    slo = SLO[spec["task"]]; rates = [float(x) for x in a.rates.split(",")] if a.rates else RATES[spec["task"]]
    pipe = Pipeline(eng, spec, Config("cpu", 1, 2)); tel = Telemetry().start(); stress = Stressors()
    rng = np.random.default_rng(0); out = a.out or f"results/charac_{a.model}.jsonl"
    os.makedirs("results", exist_ok=True)
    grid = [Config(p, k, k + 1) for p in PLACEMENTS for k in map(int, a.workers.split(","))]
    with open(out, "a") as f:
        for cond in a.conditions.split(","):
            stress.set(**CONDITIONS[cond]); time.sleep(2.0)
            for rate in rates:
                for cfg in grid:
                    pipe.set_config(cfg)
                    measure(pipe, imgs, rate, slo, 1.0, tel, rng)
                    m = measure(pipe, imgs, rate, slo, a.dur, tel, rng)
                    rec = dict(model=a.model, cond=cond, rate=rate, cfg=cfg.key(), placement=cfg.placement,
                               workers=cfg.workers, depth=cfg.depth, **m)
                    f.write(json.dumps(rec) + "\n"); f.flush()
                    print(cond, rate, cfg.key(), {k: round(v, 3) if isinstance(v, float) else v for k, v in m.items()
                                                 if k in ("p95", "miss", "thr", "power")}, flush=True)
    stress.stop(); tel.stop(); pipe.stop()
