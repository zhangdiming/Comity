from edgert import Config
import yieldrt


class Announced:
    def __init__(self, inner, table, slo, hints, ytable=None, pipe=None, miss_hi=0.02, relax=10.0):
        self.inner, self.table, self.ytable, self.pipe, self.slo, self.hints = inner, table, ytable, pipe, slo, hints
        self.miss_hi, self.relax = miss_hi, relax
        self.mode, self.t_cfg, self.off_until = "inner", -1e9, -1e9
        self.done, self.log = [], []
        self.name = "announced-yield" if ytable else "announced"

    @property
    def mask_counts(self):
        return getattr(self.inner, "mask_counts", {})

    def observe(self, req, now):
        if self.mode == "inner": self.inner.observe(req, now)
        else: self.done.append((now, req.dropped or req.t["end"] - req.t_arrive > self.slo, req.t_arrive))

    def __call__(self, st):
        now = st["now"]; cfg_inner = self.inner(st)
        announced = bool(self.hints.items) and self.inner.state is not None and self.inner.state[0] == 0
        if announced and now >= self.off_until:
            L = self.inner.loads[self.inner.state[2]]; c = self.table[L]
            cfg = (yieldrt.choose(self.pipe(), self.ytable[L], c) if self.ytable else
                   Config(c.placement, c.workers, c.depth))
            if self.mode != "announced":
                self.mode, self.t_cfg, self.done = "announced", now, []
                self.log.append((round(now, 2), "announced", cfg.key()))
            self.done = [d for d in self.done if now - d[0] <= 1.0 and d[2] >= self.t_cfg]
            miss = sum(d[1] for d in self.done) / len(self.done) if len(self.done) >= 20 else 0.0
            if now - self.t_cfg >= 1.0 and miss > self.miss_hi:
                self.off_until = now + self.relax; self.log.append((round(now, 2), "fallback", cfg.key(), round(miss, 3)))
            else:
                return cfg
        if self.mode != "inner":
            self.mode = "inner"; self.log.append((round(now, 2), "inner", cfg_inner.key() if cfg_inner else None))
        return cfg_inner
