import argparse, json, subprocess, time
import cotenant
from edgert import Engine, Pipeline, Config, spec_of
from telemetry import Telemetry
from charac import CONDITIONS
from charac2 import FIELDS
from charac3 import lat_stats
from scenario import charac, saturation
from scenario_heldout import LAT_H
from scenario_heavy import LAT_X
from scenario_duty import DutyStressors, BE_X

MODELS = ("deit_tiny", "efficientnet_lite0", "mobilenetv3_small", "yolo11n", "yolo11n_seg", "yolov8n")
NEIGHBOURS = ("gpu1", "cpu4gpu1", "lat_h1", "lat_h2", "lat_h3", "lat_h4", "be_lo", "be_hi")
LAT = {**LAT_H, **LAT_X}


def platform():
    def sh(c):
        try: return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception: return None
    return dict(l4t=sh("head -1 /etc/nv_tegra_release"), power_mode=sh("nvpmodel -q 2>/dev/null | head -1"),
                gpu_governor=sh("cat /sys/devices/platform/17000000.gpu/devfreq_dev/governor"))


def measure_alone(stress, tel, cond, dur):

    if cond in LAT:
        kw = LAT[cond]; period = 1 / float(kw["gpulat"].split(":")[1])
        stress.set(**kw); time.sleep(8.0)
        t0 = time.perf_counter(); time.sleep(2 * dur); w = tel.window(2 * dur)
        st = lat_stats(cotenant.read_lat("gpu", t0, t0 + 2 * dur), period)
        if st["ct_n"] < 0.8 * 2 * dur / period: raise RuntimeError(f"{cond}: co-tenant logged {st['ct_n']} releases")
        rec = dict(period_ms=period * 1e3, window_s=2 * dur, **st)
    elif cond in BE_X:
        stress.set(gpu=BE_X[cond]); time.sleep(6.0)
        time.sleep(2 * 4.0); w = tel.window(2 * 4.0)
        if not w.get("ct_gpu_rate"): raise RuntimeError(f"{cond}: co-tenant published no throughput")
        rec = dict(duty=BE_X[cond], window_s=8.0)
    else:
        stress.set(**CONDITIONS[cond]); time.sleep(3.0)
        time.sleep(4.0); w = tel.window(4.0)
        rec = dict(window_s=4.0)
    rec.update({k: w.get(k) for k in FIELDS})
    stress.set(); time.sleep(2.0)
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=list(MODELS)); ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--dur", type=float, default=5.0, help="charac3.py's --dur (the window is twice this)")
    ap.add_argument("--out", default="results/alone_r3922.jsonl")
    a = ap.parse_args()
    plat = platform(); print("platform", plat, flush=True)
    stress = DutyStressors(script="cotenant.py")
    with open(a.out, "a") as f:
        for rep in range(a.reps):
            for mi, model in enumerate(a.models):
                spec = spec_of(model); eng = Engine(f"models/{model}_fp16.engine"); sat = saturation(charac(model)[0])
                pipe = Pipeline(eng, spec, Config("cpu", 1, 2)); tel = Telemetry().start(); time.sleep(2.0)
                s = (rep * len(a.models) + mi) % len(NEIGHBOURS); order = NEIGHBOURS[s:] + NEIGHBOURS[:s]
                for cond in order:
                    rec = measure_alone(stress, tel, cond, a.dur)
                    row = dict(model=model, rep=rep, cond=cond, cfg="alone", sat=sat, order=order.index(cond),
                               time=time.strftime("%F %T %Z"), **plat, **rec)
                    f.write(json.dumps(row) + "\n"); f.flush()
                    print(model, rep, cond, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()
                                             if k in ("ct_p99", "ct_p50", "ct_miss", "ct_gpu_rate", "ct_cpu_rate", "gpu_load", "gpu_mhz")},
                          flush=True)
                tel.stop(); pipe.stop(); del pipe, eng
    stress.stop()
