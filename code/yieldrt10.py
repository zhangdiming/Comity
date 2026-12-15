import os, struct, threading, time
from collections import deque
import yieldrt, yieldrt8, yieldrt9
from yieldrt9 import WIN, NMIN, HI, LO, MMAX


class Hints10(yieldrt.Hints):


    def __init__(self, poll=0.25, pll_on=False, j_adapt=False):
        self.pll_on = pll_on
        self.j_adapt = j_adapt
        self._raw = {}
        self.phi = {}
        self._phi_hist = {}
        self.j_live = {}
        self._j_hist = {}
        self._active_s0 = {}
        self.pll_updates = 0
        self.pll_max_abs = 0.0
        self._plock = threading.Lock()
        super().__init__(poll=poll)
        threading.Thread(target=self._track_loop, daemon=True).start()

    @property
    def ann_ids(self):
        with self._plock:
            return {(pid, v[0]) for pid, v in self._raw.items()}

    def reset_pll(self):
        with self._plock:
            self.phi.clear(); self._phi_hist.clear()
            self.j_live.clear(); self._j_hist.clear()
            self._active_s0.clear()
            self.pll_updates = 0; self.pll_max_abs = 0.0

    def read(self):
        raw = {}
        for f in os.listdir(yieldrt.SHM):
            if not f.startswith(yieldrt.HINT) or f.endswith(".tmp"):
                continue
            try:
                pid = int(f[len(yieldrt.HINT):])
                if not os.path.exists(f"/proc/{pid}"):
                    continue
                with open(f"{yieldrt.SHM}/{f}", "rb") as fh:
                    t0, P, J = struct.unpack("<3d", fh.read(24))
                raw[pid] = (t0, P, J)
            except (OSError, ValueError, struct.error):
                pass
        with self._plock:
            for pid, (t0, P, J) in raw.items():
                old = self._raw.get(pid)
                if old is None or old[0] != t0 or old[1] != P:
                    self.phi[pid] = 0.0
                    self._phi_hist[pid] = deque(maxlen=16)
                    self._j_hist.setdefault(pid, deque(maxlen=24))
                    self._active_s0.pop(pid, None)
            for pid in list(self._raw):
                if pid not in raw:
                    self.phi.pop(pid, None); self._phi_hist.pop(pid, None)
                    self.j_live.pop(pid, None); self._j_hist.pop(pid, None)
                    self._active_s0.pop(pid, None)
            self._raw = raw
            return self._effective_locked()

    def _effective_locked(self):
        out = []
        for pid, (t0, P, J) in self._raw.items():
            t_eff = t0 + (self.phi.get(pid, 0.0) if self.pll_on else 0.0)
            j_eff = self.j_live.get(pid, J) if self.j_adapt else J
            out.append((t_eff, P, j_eff))
        return out

    def _step_track(self):
        if not (self.pll_on or self.j_adapt):
            return
        with self._plock:
            raw = dict(self._raw)
        if not raw:
            return
        now = time.perf_counter()
        changed = False
        for pid, (t0, P, J) in raw.items():
            entry = self._maps.get(f"{yieldrt.BUSY}{pid}")
            if entry is None:
                continue
            try:
                v = struct.unpack("<d", entry[1][:8])[0]
            except (ValueError, struct.error):
                continue
            s0 = self._active_s0.get(pid)
            if v > 0.0:
                if s0 != v:

                    self._active_s0[pid] = v
                    if self.pll_on:
                        with self._plock:
                            ref = t0 + self.phi.get(pid, 0.0)
                            err = (v - ref) - round((v - ref) / P) * P
                            unwrapped = self.phi.get(pid, 0.0) + err
                            hist = self._phi_hist.setdefault(pid, deque(maxlen=16))
                            hist.append(unwrapped)
                            sh = sorted(hist)

                            new_phi = sh[max(0, len(sh) // 5)]
                            self.phi[pid] = new_phi
                            self.pll_updates += 1
                            if abs(new_phi) > self.pll_max_abs:
                                self.pll_max_abs = abs(new_phi)
                            changed = True
            elif s0 is not None:
                dur = now - s0
                self._active_s0[pid] = None
                if self.j_adapt and 2e-4 <= dur <= 1.5 * P:
                    with self._plock:
                        jh = self._j_hist.setdefault(pid, deque(maxlen=24))
                        jh.append(dur)
                        if len(jh) >= 4:
                            sj = sorted(jh)
                            self.j_live[pid] = sj[max(0, len(sj) // 4)]
                            changed = True
        if changed:
            with self._plock:
                self.items = self._effective_locked()

    def _track_loop(self):
        while not self._stop:
            if (self.pll_on or self.j_adapt) and self._raw:
                self._step_track()
                time.sleep(5e-4)
            else:
                time.sleep(0.02)


class YieldPipeline10(yieldrt9.YieldPipeline9):
    def __init__(self, eng, spec, cfg, fix_c=True, g_quantile=0.50, pll_on=False, j_adapt=False, hints=None, **kw):
        self.fix_c = fix_c
        self.g_quantile = float(g_quantile)
        self.Gq = {}
        self.t_mmax = None
        if hints is None:
            hints = Hints10(pll_on=pll_on, j_adapt=j_adapt)
        super().__init__(eng, spec, cfg, hints=hints, **kw)

    def G(self, placement):
        if self.g_quantile != 0.50 and placement in self.Gq:
            return self.Gq[placement]
        return super().G(placement)

    def reset_budget(self):
        self.margin = self.m0; self.t_change = time.perf_counter()
        with self._dlock:
            self._dlog.clear()
        self.t_mmax = None

    def _conflict(self, s, e):
        if self.nowait:
            return None
        import math
        end = None
        for t0, P, J in self.hints.items:
            t0s = t0 + self.shift * P
            n0 = max(0, math.floor((s - self.guard - t0s) / P))
            r = t0s + n0 * P
            while r < e + self.guard:
                if r + J > s - self.guard:
                    end = max(end or r + J, r + J)
                r += P
        return end

    def _budget(self):
        while not self._bstop:
            time.sleep(0.25)
            if not (self.budget_on and self.yield_on):
                continue
            now = time.perf_counter()
            with self._dlock:
                d = list(self._dlog)
            since = [m for a, e, m in d if a >= max(self.t_change, now - WIN) and e <= now]
            full = [m for a, e, m in d if a >= now - WIN and e <= now] if now - self.t_change >= WIN else []
            ch = 0
            if len(since) >= NMIN and sum(since) > HI * self.budget * len(since) and self.margin < MMAX * self.slo:
                self.margin = min(MMAX * self.slo, 2 * self.margin); ch = 1
            elif self.margin > self.m0 and len(full) >= NMIN and sum(full) < LO * self.budget * len(full):
                self.margin = max(self.m0, self.margin / 2); ch = -1
            if ch:
                self.t_change = now
                if self.margin >= MMAX * self.slo - 1e-9:
                    if self.t_mmax is None:
                        self.t_mmax = now
                else:
                    self.t_mmax = None
                with self.glock:
                    self.stats["m_up" if ch > 0 else "m_down"] += 1
            self.budget_log.append((now, self.margin, sum(since), len(since)))

    def gate(self, req, placement, mode):
        if self.nowait and mode in ("predict", "react"):
            with self.glock:
                self.stats["nw_" + mode] = self.stats.get("nw_" + mode, 0) + 1
            mode = "predict"
        if not self.fix_c:
            return super(yieldrt8.YieldPipeline8, self).gate(req, placement, mode)
        G, H = self.G(placement), self.H(placement)
        waited = 0.0; forced = busy = qforced = False
        g = self.occ.get(placement, G)
        req.t["gate0"] = time.perf_counter()
        react, aimd = mode == "react", mode == "aimd"
        while mode != "off" and (True if aimd else self.hints.flags if react else self.hints.items):
            if self.qmax is not None and self.inq.qsize() > self.qmax:
                busy = True; break
            now = time.perf_counter()
            with self.glock:
                v = self.vfree
            if react:
                if not self.hints.active():
                    break
                w = self.poll
            elif aimd:
                nxt = self.t_sub + 1.0 / self.r
                if nxt <= now:
                    break
                w = nxt - now
            else:
                s = max(now + H, v)
                end = self._conflict(s, s + G)
                if end is None:
                    break
                w = max(0.0, end + self.guard - (now + H))
            c = max(now + w + H, v) + G
            if req.deadline is not None and c + self.margin > req.deadline:
                forced = True; break
            if self.qmargin and self._queue_short(req, c, g, now):
                forced = qforced = True; break
            time.sleep(max(w, 1e-4)); waited += w
        now = time.perf_counter()
        with self.glock:
            idle = self.outstanding == 0
            self.vfree = max(now + H, self.vfree) + g
            self.outstanding += 1; self.t_sub = now
            self.stats["submitted"] += 1; self.stats[mode] += 1
            if waited > 0:
                self.stats["gated"] += 1; self.stats["wait_s"] += waited
            if forced:
                self.stats["forced"] += 1
            if qforced:
                self.stats["qforced"] += 1
            if busy:
                self.stats["busy"] += 1
        req.t["gate"] = now
        if forced:
            req.t["forced"] = now
        return idle

    def _post(self):
        import json
        import cupy as cp
        from edgert import postprocess
        while True:
            item = self.postq.get()
            if item is None:
                return
            req, slot, meta = item
            slot.done.synchronize(); req.t["gpu"] = time.perf_counter()
            p = req.cfg.placement; timed = self.timed[slot.idx]
            if timed:
                es, ee = self.ev[slot.idx]; ee.synchronize()
                span = cp.cuda.get_elapsed_time(es, ee) * 1e-3
                h = req.t["dec"] - req.t["gate"] if p == "gpud" else 0.0
            with self.glock:
                if timed:
                    sp = self.spans.setdefault(p, deque(maxlen=64))
                    hs = self.hosts.setdefault(p, deque(maxlen=64))
                    hs.append(h)
                    if self.idle[slot.idx]:
                        sp.append(max(span - h, 1e-4))
                    if sp and (len(sp) < 16 or len(sp) % 4 == 0):
                        s_sp = sorted(sp)
                        self.Gc[p] = s_sp[len(s_sp) // 2]
                        qi = min(len(s_sp) - 1, max(0, int(self.g_quantile * (len(s_sp) - 1))))
                        self.Gq[p] = s_sp[qi]
                    if len(hs) < 16 or len(hs) % 4 == 0:
                        self.Hc[p] = sorted(hs)[len(hs) // 2]
                    ls = self.launches.setdefault(p, deque(maxlen=64))
                    ls.append(req.t["launch"] - req.t["gate"])
                    if len(ls) < 16 or len(ls) % 4 == 0:
                        self.Lc[p] = sorted(ls)[len(ls) // 2]
                self.outstanding -= 1
                if self.outstanding == 0:
                    self.vfree = min(self.vfree, req.t["gpu"])
            y = slot.outputs(); slot.keep = None; self._release(slot)
            req.result = json.dumps(postprocess(y, self.spec, meta)); req.t["end"] = time.perf_counter()
            if self.on_done:
                self.on_done(req)
