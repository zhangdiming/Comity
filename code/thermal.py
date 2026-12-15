import gzip, json, sys, time
import controllers as C
from run import run
from scenario import charac, saturation, parse
from telemetry import Telemetry


def idle(sec):
    tel = Telemetry().start(); t0 = time.perf_counter(); time.sleep(sec); tel.stop()
    return [dict(s, t=s["t"] - t0) for s in tel.samples]


if __name__ == "__main__":
    model = sys.argv[1]; rows, cells = charac(model); sat = saturation(rows)
    nominal_rows = [r for r in rows if r["cond"] == "nominal"]
    best = min({r["cfg"] for r in nominal_rows}, key=lambda c: (
        sum(r["miss"] for r in nominal_rows if r["cfg"] == c), sum(r["p95"] or 1e9 for r in nominal_rows if r["cfg"] == c)))

    class A: pass
    args = A(); args.model = model; args.slo = None; args.ctl_period = 0.25; args.max_workers = 5; args.max_depth = 6
    args.gpu_stressor = "yolov8n_fp32"; args.runtime = "pipeline"; args.stress_script = "cotenant.py"
    out = dict(model=model, cfg=best, sat=sat, idle_pre=idle(300))
    print("idle-pre done", out["idle_pre"][-1]["temp_c"], flush=True)
    for name, ph in (("soak", dict(dur=1200, rate=round(0.8 * sat, 1))),
                     ("soak_intf", dict(dur=600, rate=round(0.35 * sat, 1), cpu=4, gpu=1))):
        tr = run(args, [ph], C.Fixed(parse(best)), None, seed=7)
        out[name] = dict(phase=ph, records=[{k: r[k] for k in ("arrive", "lat", "dropped")} for r in tr["records"]],
                         telemetry=tr["telemetry"], slo=tr["slo"], bounds=tr["bounds"])
        print(name, "done", tr["telemetry"][-1]["temp_c"], flush=True)
    out["idle_post"] = idle(300)
    with gzip.open(f"traces/thermal_{model}.json.gz", "wt") as f: json.dump(out, f)
    print("THERMAL", model, "done", flush=True)
