import json, sys, threading, time
import numpy as np
from edgert import Engine, Pipeline, SyncRuntime, Request, Config, Slot, spec_of
from run import load_images


def serial_static(eng, spec, imgs, n=300):
    rt = SyncRuntime(eng, spec, True); rows = []
    for i in range(n):
        r = Request(i, 0, imgs[i % len(imgs)], time.perf_counter()); rt.run(r); t = r.t
        rows.append([t["dec"] - t["start"], t["pre"] - t["dec"], t["gpu"] - t["pre"], t["end"] - t["gpu"], t["end"] - t["start"]])
    a = np.array(rows[50:]) * 1e3
    return dict(decode=a[:, 0].mean(), preprocess=a[:, 1].mean(), h2d_infer_sync=a[:, 2].mean(),
                d2h_post_serialize=a[:, 3].mean(), total_mean=a[:, 4].mean(), total_p50=float(np.percentile(a[:, 4], 50)),
                serial_rps=1000 / a[:, 4].mean())


def saturate(make, imgs, n=600):
    rt = make(); done = threading.Semaphore(0); lat = []
    rt.on_done = lambda r: (lat.append(r.t["end"] - r.t["start"]), done.release())
    for i in range(60): rt.submit(Request(i, 0, imgs[i % len(imgs)], time.perf_counter()))
    for _ in range(60): done.acquire()
    lat.clear(); t0 = time.perf_counter()
    for i in range(n): rt.submit(Request(i, 0, imgs[i % len(imgs)], time.perf_counter()))
    for _ in range(n): done.acquire()
    thr = n / (time.perf_counter() - t0)

    lat.clear()
    for i in range(100):
        rt.submit(Request(i, 0, imgs[i % len(imgs)], time.perf_counter())); done.acquire()
    rt.stop()
    return dict(rps=thr, unloaded_p50_ms=float(np.percentile(lat[10:], 50) * 1e3))


def launch_cost(eng, n=200):
    import cupy as cp
    out = {}
    for g in (False, True):
        s = Slot(eng, 0, use_graph=g)
        for _ in range(20): s.run_engine()
        s.stream.synchronize(); t = time.perf_counter()
        for _ in range(n): s.run_engine()
        t1 = time.perf_counter(); s.stream.synchronize(); t2 = time.perf_counter()
        out["graph" if g else "enqueue"] = dict(cpu_ms=(t1 - t) / n * 1e3, gpu_ms=(t2 - t) / n * 1e3)
    return out


if __name__ == "__main__":
    model = sys.argv[1]; spec = spec_of(model); eng = Engine(f"models/{model}_fp16.engine")
    imgs, _ = load_images(spec["task"])
    res = dict(model=model, static=serial_static(eng, spec, imgs), launch=launch_cost(eng))
    ladder = [("pipelined", Config("cpu", 4, 5), False), ("+graphs", Config("cpu", 4, 5), True),
              ("+gpu-resize", Config("gpur", 4, 5), True), ("+gpu-decode", Config("gpud", 4, 5), True)]
    res["ladder"] = {}
    for name, cfg, g in ladder:
        res["ladder"][name] = saturate(lambda: Pipeline(eng, spec, cfg, drop_late=False, use_graph=g), imgs)
        print(name, res["ladder"][name], flush=True)
    json.dump(res, open(f"results/breakdown_{model}.json", "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))
