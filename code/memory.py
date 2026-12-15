import json, os, subprocess, sys, time

MODELS = ["mobilenetv3_small", "efficientnet_lite0", "deit_tiny", "yolov8n", "yolo11n", "yolo11n_seg"]
RUNTIMES = ["static", "pipe-d1", "pipe-d6", "pipe-d6-nograph"]


def snap(cp=None):
    from telemetry import _meminfo_all, _status
    mi = _meminfo_all()
    s = dict(used_mb=(mi["MemTotal"] - mi["MemAvailable"]) / 1024, rss_mb=_status("VmRSS") / 1024,
             nvmap_mb=mi.get("NvMapMemUsed", 0) / 1024)
    if cp is not None:
        free, total = cp.cuda.runtime.memGetInfo(); s["cuda_used_mb"] = (total - free) / 2**20
    return s


def one(model, rt):
    time.sleep(1.0); out = dict(model=model, runtime=rt, base=snap())
    import cupy as cp
    cp.cuda.Device(0).use(); cp.zeros(1); import tensorrt
    from edgert import Engine, Pipeline, SyncRuntime, Request, Config, spec_of
    from run import load_images
    out["context"] = snap(cp)
    spec = spec_of(model); eng = Engine(f"models/{model}_fp16.engine"); out["engine"] = snap(cp)
    out["engine_file_mb"] = os.path.getsize(f"models/{model}_fp16.engine") / 2**20
    out["engine_device_mb"] = eng.device_memory / 2**20
    imgs, _ = load_images(spec["task"])
    out["images_mb"] = sum(len(x) for x in imgs) / 2**20
    out["after_load"] = snap(cp)
    if rt == "static":
        r = SyncRuntime(eng, spec, True); out["runtime_snap"] = snap(cp)
        for i in range(300): r.run(Request(i, 0, imgs[i % len(imgs)], time.perf_counter()))
    else:
        d = 1 if rt == "pipe-d1" else 6
        import threading
        p = Pipeline(eng, spec, Config("gpud" if spec["task"] != "cls" else "cpu", min(d, 5), d), max_depth=d,
                     use_graph=not rt.endswith("nograph"), drop_late=False)
        out["runtime_snap"] = snap(cp); sem = threading.Semaphore(0); p.on_done = lambda r: sem.release()

        for pl in ("cpu", "gpur", "gpud"):
            p.set_config(Config(pl, min(d, 5), d))
            for i in range(100): p.submit(Request(i, 0, imgs[i % len(imgs)], time.perf_counter()))
            for _ in range(100): sem.acquire()
        p.stop()
    out["steady"] = snap(cp)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "all":
        with open("results/memory.jsonl", "a") as f:
            for m in MODELS:
                for rt in RUNTIMES:
                    r = subprocess.run([sys.executable, __file__, m, rt], capture_output=True, text=True)
                    line = [l for l in r.stdout.splitlines() if l.startswith("{")]
                    if line: f.write(line[-1] + "\n"); f.flush(); print(m, rt, "ok", flush=True)
                    else: print(m, rt, "FAILED", r.stderr[-500:], flush=True)
    else:
        one(sys.argv[1], sys.argv[2])
