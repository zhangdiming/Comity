import math
import yieldrt
from controllers_yield import Announced
from edgert import Config


def binom_sf(k, n, p):

    return max(0.0, 1.0 - sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k)))


class Announced2(Announced):
    def __init__(self, inner, table, slo, hints, ytable=None, pipe=None, miss_hi=0.02, relax=10.0, alpha=0.05,
                 cpu_busy=1.0, dwell=3.0, window=1.0, period=0.25):
        super().__init__(inner, table, slo, hints, ytable, pipe, miss_hi, relax)
        self.alpha, self.cpu_busy, self.dwell, self.window, self.period = alpha, cpu_busy, dwell, window, period
        self.cpu, self.pend, self.seen, self.t_reset = 0, 0, set(), -1e9
        self.name = "announced2-yield" if ytable else "announced2"

    def _cpu(self, st):
        now = st["now"]; ids = {h[0] for h in self.hints.items}
        if ids - self.seen:
            self.cpu, self.pend, self.t_reset, self.off_until = 0, 0, now, -1e9
            self.log.append((round(now, 2), "reset"))
        self.seen = ids
        if now - self.t_reset < self.window: return self.cpu
        obs = int(st["tel"].get("cpu_other", 0.0) >= self.cpu_busy)
        if obs == self.cpu:
            self.pend = 0
        else:
            self.pend += 1
            if self.pend >= (2 if obs > self.cpu else self.dwell / self.period):
                self.cpu, self.pend = obs, 0; self.log.append((round(now, 2), "cpu", obs))
        return self.cpu

    def __call__(self, st):
        now = st["now"]; cfg_inner = self.inner(st); cpu = self._cpu(st)
        announced = bool(self.hints.items) and self.inner.state is not None and cpu == 0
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
                self.off_until = now + self.relax; self.log.append((round(now, 2), "fallback", cfg.key(), round(k / n, 3), k, n))
            else:
                return cfg
        if self.mode != "inner":
            self.mode = "inner"; self.log.append((round(now, 2), "inner", cfg_inner.key() if cfg_inner else None))
        return cfg_inner
