import threading, time
from collections import deque
import yieldrt8

WIN, NMIN, HI, LO, MMAX = 2.0, 20, 0.5, 0.125, 0.8


class YieldPipeline9(yieldrt8.YieldPipeline8):
    def __init__(self, eng, spec, cfg, slo=None, budget=0.02, **kw):
        self.budget_on = False; self.budget, self.slo = budget, slo
        self._user_done = None; self._dlog, self._dlock = deque(maxlen=1 << 16), threading.Lock()
        self.budget_log = deque(maxlen=8192)
        super().__init__(eng, spec, cfg, **kw)
        self.m0 = self.margin; self.t_change = time.perf_counter()
        self.stats.update(m_up=0, m_down=0)
        self._bstop = False
        threading.Thread(target=self._budget, daemon=True).start()


    @property
    def on_done(self):
        return self._done if self._user_done is not None else None

    @on_done.setter
    def on_done(self, f):
        self._user_done = f

    def _done(self, req):
        end = req.t.get("end", time.perf_counter())
        miss = bool(req.dropped or (req.deadline is not None and end > req.deadline))
        with self._dlock: self._dlog.append((req.t_arrive, end, miss))
        self._user_done(req)

    def reset_stats(self):
        super().reset_stats()
        with self.glock: self.stats.update(m_up=0, m_down=0)

    def reset_budget(self):

        self.margin = self.m0; self.t_change = time.perf_counter()
        with self._dlock: self._dlog.clear()
        self.budget_log.clear()

    def _budget(self):
        while not self._bstop:
            time.sleep(0.25)
            if not (self.budget_on and self.yield_on): continue
            now = time.perf_counter()
            with self._dlock: d = list(self._dlog)
            since = [m for a, e, m in d if a >= max(self.t_change, now - WIN) and e <= now]
            full = [m for a, e, m in d if a >= now - WIN and e <= now] if now - self.t_change >= WIN else []
            ch = 0
            if len(since) >= NMIN and sum(since) > HI * self.budget * len(since) and self.margin < MMAX * self.slo:
                self.margin = min(MMAX * self.slo, 2 * self.margin); ch = 1
            elif self.margin > self.m0 and len(full) >= NMIN and sum(full) < LO * self.budget * len(full):
                self.margin = max(self.m0, self.margin / 2); ch = -1
            if ch:
                self.t_change = now
                with self.glock: self.stats["m_up" if ch > 0 else "m_down"] += 1
            self.budget_log.append((now, self.margin, sum(since), len(since)))

    def budget_stats(self, t0, t1):
        xs = [m for t, m, _, _ in self.budget_log if t0 <= t <= t1]
        return dict(margin_mean=sum(xs) / len(xs) / self.slo if xs else None,
                    margin_max=max(xs) / self.slo if xs else None)

    def stop(self):
        self._bstop = True; super().stop()
