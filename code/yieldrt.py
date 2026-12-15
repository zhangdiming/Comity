import mmap, os, queue, struct, threading, time
from collections import deque
from dataclasses import dataclass
import numpy as np, cupy as cp, cv2
from edgert import Pipeline, Config, gpu_preprocess, cpu_preprocess, jpeg_size, scale_factor, SCALED


@dataclass
class YConfig(Config):

    yld: bool = False

    def key(self):
        return super().key() + ("-y" if self.yld else "")

SHM = "/dev/shm"
HINT = "eahint_"
BUSY = "eabusy_"


def write_hint(t0, period, job):

    path = f"{SHM}/{HINT}{os.getpid()}"
    with open(path + ".tmp", "wb") as fh: fh.write(struct.pack("<3d", t0, period, job))
    os.replace(path + ".tmp", path)


class BusyFlag:


    def __init__(self):
        path = f"{SHM}/{BUSY}{os.getpid()}"
        with open(path, "wb") as fh: fh.write(bytes(8))
        self.fh = open(path, "r+b"); self.mm = mmap.mmap(self.fh.fileno(), 8)

    def begin(self, t):
        self.mm[:8] = struct.pack("<d", t)

    def end(self):
        self.mm[:8] = bytes(8)


def choose(pipe, ycfg, other):

    if pipe.hints.items and pipe.advise(ycfg.placement) != "off":
        return YConfig(ycfg.placement, ycfg.workers, ycfg.depth, yld=True)
    return Config(other.placement, other.workers, other.depth)


def clear_hints():
    for f in os.listdir(SHM):
        if f.startswith(HINT) or f.startswith(BUSY):
            try: os.unlink(f"{SHM}/{f}")
            except OSError: pass


class Hints:


    def __init__(self, poll=0.25):
        self.items, self.flags, self._maps, self.poll, self._stop = [], [], {}, poll, False
        threading.Thread(target=self._run, daemon=True).start()

    def active(self):

        try:
            return any(m[:8] != bytes(8) for m in self.flags)
        except ValueError:
            return False

    def _read_flags(self):
        for f in os.listdir(SHM):
            if f.startswith(BUSY) and f not in self._maps:
                try:
                    fh = open(f"{SHM}/{f}", "rb"); self._maps[f] = (fh, mmap.mmap(fh.fileno(), 8, prot=mmap.PROT_READ))
                except (OSError, ValueError):
                    pass
        for f in list(self._maps):
            if not os.path.exists(f"/proc/{f[len(BUSY):]}"):
                self._maps.pop(f)
        self.flags = [m for _, m in self._maps.values()]

    def read(self):
        items = []
        for f in os.listdir(SHM):
            if not f.startswith(HINT) or f.endswith(".tmp"): continue
            try:
                if not os.path.exists(f"/proc/{int(f[len(HINT):])}"): continue
                with open(f"{SHM}/{f}", "rb") as fh: items.append(struct.unpack("<3d", fh.read(24)))
            except (OSError, ValueError, struct.error):
                pass
        return items

    def _run(self):
        while not self._stop:
            self.items = self.read(); self._read_flags(); time.sleep(self.poll)

    def stop(self):
        self._stop = True


class YieldPipeline(Pipeline):
    def __init__(self, eng, spec, cfg, guard=0.5e-3, margin=10e-3, qmax=None, hints=None, occ=None, sat=None, **kw):

        self.yield_on = False; self.guard, self.margin, self.qmax, self.shift = guard, margin, qmax, 0.0

        self.mode, self.poll, self.occ, self.sat = "predict", 2e-4, dict(occ or {}), sat
        self.rho_p, self.rho_r, self.headroom, self.band = 0.6, 0.9, 0.7, 1.1
        self.entries, self.elock = deque(maxlen=4096), threading.Lock()
        self._auto, self._t_auto, self._cur = {}, -1.0, {}
        self.hints = hints if hints is not None else Hints()
        self.glock = threading.Lock(); self.vfree = 0.0; self.outstanding = 0
        self.spans, self.hosts = {}, {}
        self.Gc, self.Hc = {}, {}
        self.launches, self.Lc = {}, {}
        self.stats = dict(gated=0, wait_s=0.0, forced=0, busy=0, submitted=0, predict=0, react=0, off=0)
        max_depth = kw.get("max_depth", 6)
        self.ev = {i: (cp.cuda.Event(), cp.cuda.Event()) for i in range(max_depth)}
        self.idle = {i: False for i in range(max_depth)}
        self.smode = {i: "off" for i in range(max_depth)}
        self.timed = {i: False for i in range(max_depth)}

        self.subq = queue.Queue()
        super().__init__(eng, spec, cfg, **kw)
        self._spawn(self._submitter)

    def set_config(self, cfg):
        ok = super().set_config(cfg)
        if ok: self.yield_on = bool(getattr(cfg, "yld", False))
        return ok


    def G(self, placement):
        return self.Gc.get(placement, self.occ.get(placement, 5e-3))

    def H(self, placement):
        return self.Hc.get(placement, 0.0)

    def L(self, placement):
        return self.Lc.get(placement, 0.0)

    def reset_stats(self):
        with self.glock: self.stats = dict(gated=0, wait_s=0.0, forced=0, busy=0, submitted=0, predict=0, react=0, off=0)

    def _conflict(self, s, e):

        end = None
        for t0, P, J in self.hints.items:
            t0 = t0 + self.shift * P
            r = t0 + np.floor((s - self.guard - t0) / P) * P
            while r < e + self.guard:
                if r + J > s - self.guard: end = max(end or r + J, r + J)
                r += P
        return end

    def rate(self, win=2.0):

        now, n = time.perf_counter(), 0
        with self.elock:
            for t in reversed(self.entries):
                if now - t > win: break
                n += 1
        return n / win

    def advise(self, placement):

        now = time.perf_counter()
        if now - self._t_auto >= 0.25: self._auto, self._t_auto = {}, now
        if placement not in self._auto:
            items = self.hints.items
            if not items: return "off"
            lam, G = self.rate(), self.G(placement); u = lam * self.occ.get(placement, G)
            fp = 1.0 - sum((J + 2 * self.guard + G / 2) / P for _, P, J in items)
            fr = 1.0 - sum(J / P for _, P, J in items)
            cur = self._cur.get(placement)
            b = lambda m: self.band if cur == m else 1.0
            yielding = cur in ("predict", "react")
            m = ("off" if self.sat and lam > self.headroom * self.sat * (self.band if yielding else 1.0) else
                 "predict" if u <= self.rho_p * fp * b("predict") else
                 "react" if self.hints.flags and u <= self.rho_r * fr * b("react") else "off")
            self._auto[placement] = self._cur[placement] = m
        return self._auto[placement]

    def gate_mode(self, placement):

        if not (self.yield_on and self.hints.items): return "off"
        return self.advise(placement) if self.mode == "auto" else self.mode

    def gate(self, req, placement, mode):
        G, H = self.G(placement), self.H(placement); waited = 0.0; forced = busy = False
        req.t["gate0"] = time.perf_counter()
        react = mode == "react"
        while mode != "off" and (self.hints.flags if react else self.hints.items):
            if self.qmax is not None and self.inq.qsize() > self.qmax:
                busy = True; break
            now = time.perf_counter()
            if react:
                if not self.hints.active(): break
                w = self.poll
            else:
                with self.glock: s = max(now + H, self.vfree)
                end = self._conflict(s, s + G)
                if end is None: break
                w = end + self.guard - s
            if req.deadline is not None and now + w + H + G + self.margin > req.deadline:
                forced = True; break
            time.sleep(max(w, 1e-4)); waited += w
        now = time.perf_counter()
        with self.glock:
            idle = self.outstanding == 0
            self.vfree = max(now + H, self.vfree) + self.occ.get(placement, G); self.outstanding += 1
            self.stats["submitted"] += 1; self.stats[mode] += 1
            if waited > 0: self.stats["gated"] += 1; self.stats["wait_s"] += waited
            if forced: self.stats["forced"] += 1
            if busy: self.stats["busy"] += 1
        req.t["gate"] = now
        if forced: req.t["forced"] = now
        return idle


    def _worker(self, wid):
        while True:
            with self.cv:
                while not self._stop and wid >= self.cfg.workers: self.cv.wait(0.05)
            if self._stop: return
            try:
                req = self.inq.get(timeout=0.05)
            except Exception:
                continue
            req.t["deq"] = time.perf_counter()
            with self.elock: self.entries.append(req.t["deq"])
            if self.drop_late and req.deadline is not None and req.t["deq"] > req.deadline:
                req.dropped = True; req.t["end"] = req.t["deq"]
                if self.on_done: self.on_done(req)
                continue
            slot, cfg = self._acquire(wid)
            if slot is None: return
            req.cfg = cfg; req.slot = slot.idx; req.t["start"] = time.perf_counter()
            mode = self.smode[slot.idx] = self.gate_mode(cfg.placement)
            req.t["m_" + mode] = req.t["start"]
            if mode != "off" and cfg.placement != "gpud":
                st = self._cpu_part(req, slot, cfg.placement); req.t["sub"] = time.perf_counter()
                self.subq.put((req, slot, cfg.placement, st)); continue
            self._launch(req, slot, self._prepare(req, slot, cfg.placement))

    def _submitter(self):
        while True:
            item = self.subq.get()
            if item is None: return
            req, slot, p, st = item
            self._launch(req, slot, self._gpu_part(req, slot, p, st))

    def _launch(self, req, slot, meta):
        req.t["pre"] = time.perf_counter(); slot.run_engine()
        if self.timed[slot.idx]: self.ev[slot.idx][1].record(slot.stream)
        req.t["launch"] = time.perf_counter()
        self.postq.put((req, slot, meta))

    def _gpu_start(self, req, slot, placement):
        mode = self.smode[slot.idx]; self.idle[slot.idx] = self.gate(req, placement, mode)
        self.timed[slot.idx] = mode != "off" or self.stats["submitted"] % 8 == 0
        if self.timed[slot.idx]: self.ev[slot.idx][0].record(slot.stream)

    def _cpu_part(self, req, slot, placement):

        spec = self.spec
        if placement in ("cpu", "cpus"):
            f = 1
            if placement == "cpus":
                hw = jpeg_size(req.jpeg); f = scale_factor(*hw, spec) if hw else 1
            img = cv2.imdecode(req.jpeg, SCALED[f] if f > 1 else cv2.IMREAD_COLOR); req.t["dec"] = time.perf_counter()
            r, left, top = cpu_preprocess(img, spec, slot.h_in)
            return (r / f if r else r, left, top)
        img = cv2.imdecode(req.jpeg, cv2.IMREAD_COLOR); req.t["dec"] = time.perf_counter()
        H, W = img.shape[:2]; n = H * W * 3
        np.copyto(slot.h_frame[:n].reshape(H, W, 3), img)
        return (H, W, n)

    def _gpu_part(self, req, slot, placement, st):
        self._gpu_start(req, slot, placement)
        if placement in ("cpu", "cpus"):
            slot.h2d(slot.d_in, slot.h_in, slot.h_in.nbytes); return st
        H, W, n = st
        slot.h2d(slot.d_frame, slot.h_frame, n)
        return gpu_preprocess(slot.d_frame, H, W, W * 3, 1, self.spec, slot.d_in, slot.stream)

    def _prepare(self, req, slot, placement):
        if placement != "gpud": return self._gpu_part(req, slot, placement, self._cpu_part(req, slot, placement))
        spec = self.spec
        self._gpu_start(req, slot, placement)
        im = self._decoder().decode(req.jpeg.tobytes(), cuda_stream=slot.stream.ptr); req.t["dec"] = time.perf_counter()
        H, W = im.shape[:2]; src = cp.asarray(im); slot.keep = (im, src)
        return gpu_preprocess(src, H, W, src.strides[0], 0, spec, slot.d_in, slot.stream)

    def _post(self):
        import json
        from edgert import postprocess
        while True:
            item = self.postq.get()
            if item is None: return
            req, slot, meta = item; slot.done.synchronize(); req.t["gpu"] = time.perf_counter()
            p = req.cfg.placement; timed = self.timed[slot.idx]
            if timed:
                es, ee = self.ev[slot.idx]; ee.synchronize(); span = cp.cuda.get_elapsed_time(es, ee) * 1e-3
                h = req.t["dec"] - req.t["gate"] if p == "gpud" else 0.0
            with self.glock:
                if timed:
                    sp = self.spans.setdefault(p, deque(maxlen=64)); hs = self.hosts.setdefault(p, deque(maxlen=64))
                    hs.append(h)
                    if self.idle[slot.idx]: sp.append(max(span - h, 1e-4))
                    if sp and (len(sp) < 16 or len(sp) % 4 == 0): self.Gc[p] = sorted(sp)[len(sp) // 2]
                    if len(hs) < 16 or len(hs) % 4 == 0: self.Hc[p] = sorted(hs)[len(hs) // 2]
                    ls = self.launches.setdefault(p, deque(maxlen=64)); ls.append(req.t["launch"] - req.t["gate"])
                    if len(ls) < 16 or len(ls) % 4 == 0: self.Lc[p] = sorted(ls)[len(ls) // 2]
                self.outstanding -= 1
                if self.outstanding == 0: self.vfree = min(self.vfree, req.t["gpu"])
            y = slot.outputs(); slot.keep = None; self._release(slot)
            req.result = json.dumps(postprocess(y, self.spec, meta)); req.t["end"] = time.perf_counter()
            if self.on_done: self.on_done(req)

    def stop(self):
        self.hints.stop(); self.subq.put(None); super().stop()
