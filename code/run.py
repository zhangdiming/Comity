import argparse, glob, gzip, json, os, queue, random, signal, subprocess, sys, threading, time
import numpy as np
from edgert import Engine, Pipeline, SyncRuntime, Request, Config, spec_of, PLACEMENTS
from telemetry import Telemetry
import controllers as C

SLO = {"cls": 0.050, "det": 0.100, "seg": 0.150}


def load_images(task, n=200, seed=0):
    files = sorted(glob.glob("data/pv/*.jpg" if task == "cls" else "data/frames/*.jpg"))
    random.Random(seed).shuffle(files)
    return [np.fromfile(f, np.uint8) for f in files[:n]], [os.path.basename(f) for f in files[:n]]


class Stressors:


    def __init__(self, gpu_model="yolov8n_fp32", script="stress.py"):
        self.procs = {}; self.gpu_model = gpu_model; self.script = script
        if script == "cotenant.py":
            import cotenant; cotenant.clear()

    def set(self, cpu=0, gpu=0, mem=0, gpulat=None, cpulat=None):

        want = {"cpu": cpu, "gpu": gpu, "mem": mem, "gpulat": gpulat, "cpulat": cpulat}
        for k, v in want.items():
            if self.procs.get(k, (None, 0))[1] != v:
                self._kill(k)
                if v:
                    arg = self.gpu_model if k == "gpu" else str(v)
                    procs = [subprocess.Popen([sys.executable, self.script, k, arg], stdout=subprocess.DEVNULL,
                                              stderr=subprocess.DEVNULL, start_new_session=True)
                             for _ in range(v if k == "gpu" else 1)]
                    self.procs[k] = (procs, v)
        if mem: time.sleep(0.5)

    def _kill(self, k):
        if k in self.procs:
            for p in self.procs[k][0]:
                os.killpg(p.pid, signal.SIGKILL); p.wait()
            del self.procs[k]

    def stop(self):
        for k in list(self.procs): self._kill(k)
        if self.script == "cotenant.py":
            import cotenant; cotenant.clear()


class SyncServer:


    def __init__(self, rt):
        self.rt = rt; self.inq = queue.Queue(); self.on_done = None; self.cfg = None
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, r): self.inq.put(r)
    def queue_len(self): return self.inq.qsize()
    def set_config(self, cfg): return True
    def stop(self): self.inq.put(None)

    def _loop(self):
        while True:
            r = self.inq.get()
            if r is None: return
            r.t["deq"] = time.perf_counter()
            if r.deadline is not None and r.t["deq"] > r.deadline:
                r.dropped = True; r.t["end"] = r.t["deq"]
            else:
                self.rt.run(r)
            self.on_done(r)


def run(args, phases, controller=None, out=None, warmup=3.0, seed=1, extra=None):
    spec = spec_of(args.model); eng = Engine(f"models/{args.model}_fp16.engine")
    imgs, names = load_images(spec["task"]); slo = SLO[spec["task"]] if args.slo is None else args.slo
    if args.runtime in ("generic", "static"):
        server = SyncServer(SyncRuntime(eng, spec, prealloc=args.runtime == "static"))
    else:
        server = Pipeline(eng, spec, Config("cpu", 2, 3), max_workers=args.max_workers, max_depth=args.max_depth)
    done, lock = [], threading.Lock()

    def on_done(r):
        with lock: done.append(r)
        if controller is not None and hasattr(controller, "observe"): controller.observe(r, time.perf_counter())
    server.on_done = on_done
    tel = Telemetry().start(); stress = Stressors(args.gpu_stressor, getattr(args, "stress_script", "stress.py")); rng = np.random.default_rng(seed)

    plan = [dict(phases[0], dur=warmup, warm=True)] + [dict(p, warm=False) for p in phases]
    arrivals = []; t = 0.0; ctl_log = []; rid = 0; ctl_cpu = []
    t_start = time.perf_counter(); bounds = []
    for pi, ph in enumerate(plan):
        stress.set(ph.get("cpu", 0), ph.get("gpu", 0), ph.get("mem", 0), ph.get("gpulat"), ph.get("cpulat"))
        t0 = time.perf_counter(); bounds.append((pi - 1, t0)); next_ctl = t0
        rate = ph["rate"]; next_arr = t0 + rng.exponential(1 / rate)
        while True:
            now = time.perf_counter()
            if now - t0 >= ph["dur"]: break
            if controller is not None and now >= next_ctl:
                with lock: n_done = len(done)
                st = dict(now=now, phase=max(pi - 1, 0), tel=tel.window(1.0), qlen=server.queue_len(),
                          inflight=getattr(server, "inflight", 0),
                          lam=_rate(arrivals, now, 2.0))
                c0 = time.thread_time(); cfg = controller(st); ctl_cpu.append(time.thread_time() - c0)
                if cfg is not None and cfg != getattr(server, "cfg", None): server.set_config(cfg)
                ctl_log.append((now - t_start, pi - 1, getattr(server, "cfg", Config()).key() if server.cfg else "sync",
                                st["qlen"], round(st["lam"], 1)))
                next_ctl = now + args.ctl_period
            if now >= next_arr:
                j = rid % len(imgs)
                r = Request(rid, 0, imgs[j], now, now + slo); r.t["phase"] = pi - 1; r.t["img"] = j
                server.submit(r); arrivals.append(now); rid += 1
                next_arr += rng.exponential(1 / rate)
            else:
                wake = min(next_arr, next_ctl) if controller is not None else next_arr
                time.sleep(max(0.0, wake - now))
    t_end = time.perf_counter()
    time.sleep(1.0)

    ct_lat = {}
    if getattr(args, "stress_script", "stress.py") == "cotenant.py":
        import cotenant
        ends = [b for _, b in bounds[2:]] + [t_end]
        for (pi, t0), t1, ph in zip(bounds[1:], ends, phases):
            kind = "gpu" if ph.get("gpulat") else "cpu" if ph.get("cpulat") else None
            if kind:
                lat = cotenant.read_lat(kind, t0, t1)
                ct_lat[pi] = dict(kind=kind, lat_ms=[None if np.isnan(x) else round(float(x) * 1e3, 3) for x in lat])
    stress.stop(); tel.stop(); server.stop()
    recs = []
    with lock:
        for r in done:
            if r.t.get("phase", -1) < 0: continue
            recs.append(dict(rid=r.rid, phase=r.t["phase"], img=r.t["img"], arrive=r.t_arrive - t_start,
                             dropped=r.dropped, lat=r.t["end"] - r.t_arrive,
                             stages={k: v - r.t_arrive for k, v in r.t.items() if isinstance(v, float)},
                             cfg=r.cfg.key() if r.cfg else args.runtime, result=r.result))
    n_sent = sum(1 for a in arrivals if a >= bounds[1][1])
    trace = dict(args=vars(args), phases=phases, slo=slo, sent=n_sent, records=recs, ct_lat=ct_lat,
                 telemetry=[dict(s, t=s["t"] - t_start) for s in tel.samples], ctl=ctl_log,
                 controller=getattr(controller, "name", "none"), ctl_events=getattr(controller, "log", []),
                 mask_counts=getattr(controller, "mask_counts", {}), switches=getattr(server, "switches", 0),
                 bounds=[(p, b - t_start) for p, b in bounds], duration=t_end - t_start,
                 ctl_cpu_ms=[x * 1e3 for x in ctl_cpu],
                 engine_device_mb=eng.device_memory / 2**20, **(extra or {}))
    if out:
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        with gzip.open(out, "wt") as f: json.dump(trace, f)
    return trace


def _rate(arr, now, win):
    n = 0
    for a in reversed(arr):
        if now - a > win: break
        n += 1
    return n / win


def summarize(tr):
    recs = tr["records"]; slo = tr["slo"]; out = []
    for ph in sorted(set(r["phase"] for r in recs)):
        rs = [r for r in recs if r["phase"] == ph]; ok = [r["lat"] for r in rs if not r["dropped"]]
        miss = sum(1 for r in rs if r["dropped"] or r["lat"] > slo)
        tl = [s for s in tr["telemetry"] if tr["bounds"][ph + 1][1] <= s["t"] < (tr["bounds"][ph + 2][1] if ph + 2 < len(tr["bounds"]) else 1e9)]
        pw = np.mean([s["power_w"] for s in tl]) if tl else float("nan")
        out.append(dict(phase=ph, n=len(rs), p50=np.percentile(ok, 50) * 1e3 if ok else None,
                        p95=np.percentile(ok, 95) * 1e3 if ok else None, p99=np.percentile(ok, 99) * 1e3 if ok else None,
                        miss=miss / max(len(rs), 1), drop=sum(r["dropped"] for r in rs) / max(len(rs), 1),
                        thr=len(ok) / tr["phases"][ph]["dur"], power=pw))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n"); ap.add_argument("--runtime", default="pipeline")
    ap.add_argument("--cfg", default=None, help="fixed config placement,workers,depth")
    ap.add_argument("--scenario", default='[{"dur":10,"rate":30}]'); ap.add_argument("--out", default=None)
    ap.add_argument("--slo", type=float, default=None); ap.add_argument("--ctl-period", type=float, default=0.25)
    ap.add_argument("--max-workers", type=int, default=5); ap.add_argument("--max-depth", type=int, default=6)
    ap.add_argument("--gpu-stressor", default="yolov8n_fp32")
    a = ap.parse_args(); phases = json.loads(a.scenario)
    ctl = None
    if a.cfg:
        p, w, d = a.cfg.split(","); ctl = C.Fixed(Config(p, int(w), int(d)))
    tr = run(a, phases, ctl, a.out)
    for s in summarize(tr): print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}))
