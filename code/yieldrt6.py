import struct, threading, time
from collections import deque
import numpy as np
import yieldrt

QN = 16


class YieldPipeline6(yieldrt.YieldPipeline):
    def __init__(self, eng, spec, cfg, theta=0.2, alpha=0.05, beta=0.5, kappa=0.5, r_min=0.1, **kw):
        self.qmargin = False
        self.pending, self.plock = deque(), threading.Lock()
        self.theta, self.alpha, self.beta, self.kappa, self.r_min = theta, alpha, beta, kappa, r_min
        self.t_sub = 0.0
        super().__init__(eng, spec, cfg, **kw)
        self.stats.update(aimd=0, qforced=0)
        self.r = self.sat or 1e9
        self.aimd_log = deque(maxlen=4096)
        self._lstop = False
        threading.Thread(target=self._limiter, daemon=True).start()

    def reset_stats(self):
        super().reset_stats()
        with self.glock: self.stats.update(aimd=0, qforced=0)

    def reset_limiter(self):
        self.r = self.sat or 1e9; self.aimd_log.clear()

    def submit(self, req):
        with self.plock:
            while self.pending and (self.pending[0].dropped or "gate" in self.pending[0].t): self.pending.popleft()
            self.pending.append(req)
        super().submit(req)

    def gate_mode(self, placement):
        if self.mode == "aimd": return "aimd" if self.yield_on else "off"
        return super().gate_mode(placement)


    def _behind(self, req, now):

        with self.plock:
            while self.pending and (self.pending[0].dropped or "gate" in self.pending[0].t): self.pending.popleft()
            ds = [r.deadline for r in self.pending if r is not req and not r.dropped and "gate" not in r.t
                  and r.deadline is not None and r.deadline > now]
        return sorted(ds)[:QN]

    def _queue_short(self, req, t_done, g, now):
        return any(t_done + (k + 1) * g + self.margin > d for k, d in enumerate(self._behind(req, now)))


    def gate(self, req, placement, mode):
        G, H = self.G(placement), self.H(placement); waited = 0.0; forced = busy = qforced = False
        g = self.occ.get(placement, G)
        req.t["gate0"] = time.perf_counter()
        react, aimd = mode == "react", mode == "aimd"
        while mode != "off" and (True if aimd else self.hints.flags if react else self.hints.items):
            if self.qmax is not None and self.inq.qsize() > self.qmax:
                busy = True; break
            now = time.perf_counter()
            if react:
                if not self.hints.active(): break
                w = self.poll
            elif aimd:
                nxt = self.t_sub + 1.0 / self.r
                if nxt <= now: break
                w = nxt - now
            else:
                with self.glock: s = max(now + H, self.vfree)
                end = self._conflict(s, s + G)
                if end is None: break
                w = end + self.guard - s
            if req.deadline is not None and now + w + H + G + self.margin > req.deadline:
                forced = True; break
            if self.qmargin and self._queue_short(req, now + w + H + G, g, now):
                forced = qforced = True; break
            time.sleep(max(w, 1e-4)); waited += w
        now = time.perf_counter()
        with self.glock:
            idle = self.outstanding == 0
            self.vfree = max(now + H, self.vfree) + g; self.outstanding += 1; self.t_sub = now
            self.stats["submitted"] += 1; self.stats[mode] += 1
            if waited > 0: self.stats["gated"] += 1; self.stats["wait_s"] += waited
            if forced: self.stats["forced"] += 1
            if qforced: self.stats["qforced"] += 1
            if busy: self.stats["busy"] += 1
        req.t["gate"] = now
        if forced: req.t["forced"] = now
        return idle


    def _limiter(self):
        start, ends, t_upd = {}, deque(maxlen=8192), time.perf_counter()
        while not self._lstop:
            if not (self.mode == "aimd" and self.yield_on):
                start.clear(); ends.clear(); t_upd = time.perf_counter(); time.sleep(0.05); continue
            now = time.perf_counter()
            for m in list(self.hints.flags):
                try:
                    v = struct.unpack("<d", m[:8])[0]
                except (ValueError, struct.error):
                    continue
                k = id(m); s0 = start.get(k)
                if v != 0.0:
                    if s0 != v: start[k] = v
                elif s0 is not None:
                    ends.append((now, now - s0)); start[k] = None
            if now - t_upd >= 0.25:
                t_upd = now
                rec = [d for t, d in ends if now - t <= 0.25]; ref = [d for t, d in ends if now - t <= 10.0]
                slowed = bool(rec) and len(ref) >= 20 and np.percentile(rec, 90) > (1 + self.theta) * np.percentile(ref, 10)
                sat = self.sat or 1e9
                floor = min(sat, max(self.r_min * sat, (1 + self.kappa) * self.rate()))
                self.r = max(floor, self.r * self.beta) if slowed else min(sat, self.r + self.alpha * sat)
                self.aimd_log.append((now, self.r, slowed))
            time.sleep(5e-4)

    def limiter_stats(self, t0, t1):
        xs = [(r, s) for t, r, s in self.aimd_log if t0 <= t <= t1]
        sat = self.sat or 1e9
        return dict(aimd_r=float(np.mean([r for r, _ in xs]) / sat) if xs else None,
                    aimd_slowed=float(np.mean([s for _, s in xs])) if xs else None)

    def stop(self):
        self._lstop = True; super().stop()
