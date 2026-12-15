import json, threading, time
from edgert import Engine, Pipeline, Config, Request, spec_of
from run import load_images

spec = spec_of("yolov8n_seg"); eng = Engine("models/yolov8n_seg_fp16.engine"); imgs, _ = load_images(spec["task"])
for p in ("cpu", "gpur", "gpud", "cpus"):
    pipe = Pipeline(eng, spec, Config(p, 1, 2)); done = []; ev = threading.Event()
    pipe.on_done = lambda r: (done.append(r), len(done) == 4 and ev.set())
    for i in range(4): pipe.submit(Request(i, 0, imgs[i], time.perf_counter(), None))
    ev.wait(30); pipe.stop()
    print(p, [len(json.loads(r.result)) if r.result else None for r in done], flush=True)
