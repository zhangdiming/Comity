from controllers_yield3 import Announced2, binom_sf
import yieldrt
from edgert import Config


class Announced3(Announced2):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.nfb, self.t_fb, self.hold_min, self.back = 0, -1e9, 0.0, []
        self.name = "announced3-yield" if self.ytable else "announced3"

    def observe(self, req, now):
        super().observe(req, now)
        if self.mode == "inner" and now < self.off_until:
            self.back.append((now, req.dropped or req.t["end"] - req.t_arrive > self.slo, req.t_arrive))

    def _cpu(self, st):
        t = self.t_reset; cpu = super()._cpu(st)
        if self.t_reset != t: self.nfb, self.back = 0, []
        return cpu

    def __call__(self, st):
        now = st["now"]; cfg_inner = self.inner(st); cpu = self._cpu(st)
        announced = bool(self.hints.items) and self.inner.state is not None and cpu == 0
        if announced and now < self.off_until and now - self.t_fb >= self.hold_min:
            self.back = [d for d in self.back if now - d[0] <= self.window and d[2] >= self.t_fb]
            n = len(self.back); k = sum(d[1] for d in self.back)
            if n >= 20 and k <= self.miss_hi * n:
                self.off_until = now; self.log.append((round(now, 2), "recovered", round(now - self.t_fb, 2), k, n))
        if announced and now >= self.off_until:
            L = self.inner.loads[self.inner.state[2]]; c = self.table[L]
            cfg = (yieldrt.choose(self.pipe(), self.ytable[L], c) if self.ytable else
                   Config(c.placement, c.workers, c.depth))
            if self.mode != "announced":
                self.mode, self.t_cfg, self.done = "announced", now, []
                self.log.append((round(now, 2), "announced", cfg.key()))
            self.done = [d for d in self.done if now - d[0] <= 1.0 and d[2] >= self.t_cfg]
            n = len(self.done); k = sum(d[1] for d in self.done)
            if now - self.t_cfg >= 1.0 and n >= 20 and k > 0 and binom_sf(k, n, self.miss_hi) < self.alpha:
                self.nfb += 1; self.t_fb, self.back = now, []
                self.hold_min = min(self.window * 2 ** (self.nfb - 1), self.relax); self.off_until = now + self.relax
                self.log.append((round(now, 2), "fallback", cfg.key(), round(k / n, 3), k, n, self.hold_min))
            else:
                return cfg
        if self.mode != "inner":
            self.mode = "inner"; self.log.append((round(now, 2), "inner", cfg_inner.key() if cfg_inner else None))
        return cfg_inner
