import controllers_yield3 as CY3
import yieldrt
from edgert import Config
from yieldrt9 import MMAX


class Announced10(CY3.Announced2):
    def __init__(self, inner, table, slo, hints, sat, ytable=None, pipe=None, loads=(0.35, 0.6, 0.8),
                 load_margin=0.1, sat_gate=True, reset_on_ann=True, **kw):
        super().__init__(inner, table, slo, hints, ytable=ytable, pipe=pipe, **kw)
        self.sat = sat
        self.loads = loads
        self.load_margin = load_margin
        self.sat_gate = sat_gate
        self.reset_on_ann = reset_on_ann
        self.lvl = 0
        self.lvl_pend = 0
        self.name = "comity-full" if (ytable and sat_gate) else ("announced10-yield" if ytable else "announced10")

    def observe(self, req, now):
        if self.mode == "inner":
            if hasattr(self.inner, "observe"):
                self.inner.observe(req, now)
        else:
            self.done.append((now, req.dropped or req.t["end"] - req.t_arrive > self.slo, req.t_arrive))

    def _load_level(self, st):
        if getattr(self.inner, "state", None) is not None and hasattr(self.inner, "loads"):
            return self.inner.loads[self.inner.state[2]]
        lam = st["lam"]
        obs = next((i for i, L in enumerate(self.loads) if lam <= L * self.sat * (1 + self.load_margin)),
                   len(self.loads) - 1)
        if obs == self.lvl:
            self.lvl_pend = 0
        else:
            self.lvl_pend += 1
            if self.lvl_pend >= (2 if obs > self.lvl else self.dwell / self.period):
                self.lvl, self.lvl_pend = obs, 0
        return self.loads[self.lvl]

    def _cpu(self, st):
        now = st["now"]
        ann = getattr(self.hints, "ann_ids", None)
        ids = ann if ann is not None else {h[0] for h in self.hints.items}
        if ids - self.seen:
            self.cpu, self.pend, self.t_reset, self.off_until = 0, 0, now, -1e9
            p = self.pipe() if self.pipe else None
            if self.reset_on_ann and p is not None and getattr(p, "budget_on", False):
                p.reset_budget()
            self.log.append((round(now, 2), "reset"))
        self.seen = ids
        if now - self.t_reset < self.window:
            return self.cpu
        obs = int(st["tel"].get("cpu_other", 0.0) >= self.cpu_busy)
        if obs == self.cpu:
            self.pend = 0
        else:
            self.pend += 1
            if self.pend >= (2 if obs > self.cpu else self.dwell / self.period):
                self.cpu, self.pend = obs, 0
                self.log.append((round(now, 2), "cpu", obs))
        return self.cpu

    def __call__(self, st):
        now = st["now"]
        cfg_inner = self.inner(st)
        L = self._load_level(st)
        cpu = self._cpu(st)
        if bool(self.hints.items) and cpu == 0 and now >= self.off_until:
            c = self.table[L]
            p = self.pipe() if self.pipe else None
            cfg = (yieldrt.choose(p, self.ytable[L], c) if self.ytable else
                   Config(c.placement, c.workers, c.depth))
            if self.mode != "announced":
                self.mode, self.t_cfg, self.done = "announced", now, []
                self.log.append((round(now, 2), "announced", cfg.key()))
            t_ref = self.t_cfg
            can_fb = now - self.t_cfg >= 1.0
            if self.sat_gate and p is not None and getattr(p, "budget_on", False):
                t_mm = getattr(p, "t_mmax", None)
                if t_mm is None or p.margin < MMAX * self.slo - 1e-9 or now - t_mm < 1.0:
                    can_fb = False
                else:
                    t_ref = max(self.t_cfg, t_mm)
            self.done = [d for d in self.done if now - d[0] <= 1.0 and d[2] >= self.t_cfg]
            recent = [d for d in self.done if d[2] >= t_ref]
            n = len(recent); k = sum(d[1] for d in recent)
            if can_fb and n >= 20 and k > 0 and CY3.binom_sf(k, n, self.miss_hi) < self.alpha:
                self.off_until = now + self.relax
                self.log.append((round(now, 2), "fallback", cfg.key(), round(k / n, 3), k, n))
            else:
                return cfg
        if self.mode != "inner":
            self.mode = "inner"
            self.log.append((round(now, 2), "inner", cfg_inner.key() if cfg_inner else None))
        return cfg_inner
