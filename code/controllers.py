import math, time
from edgert import Config, PLACEMENTS


class Fixed:
    name = "fixed"

    def __init__(self, cfg):
        self.cfg = cfg

    def __call__(self, st):
        return self.cfg


class PhaseOracle:
    name = "oracle"

    def __init__(self, cfgs):
        self.cfgs = cfgs

    def __call__(self, st):
        return self.cfgs[st["phase"]]


class EMA:
    def __init__(self, beta=0.2):
        self.beta, self.v, self.n, self.t = beta, None, 0, 0.0

    def add(self, x, now):
        self.v = x if self.v is None else (1 - self.beta) * self.v + self.beta * x; self.n += 1; self.t = now


class EdgeAdaRT:
    name = "edgeadart"

    def __init__(self, profile, max_workers=5, max_depth=6, ncpu=6, target_util=0.75, dwell=2.0,
                 probe_every=30.0, probe_len=0.5, shift_cpu=1.5, shift_gpu=0.3, min_mem_mb=600, hysteresis=0.10,
                 probe_ratio=1.5, slot_term=False):

        self.w = {p: EMA() for p in PLACEMENTS}; self.l = {p: EMA() for p in PLACEMENTS}


        self.s = {p: EMA() for p in PLACEMENTS}; self.slot_term = slot_term
        if slot_term: self.name = "edgeadart-slot"
        self.mu_cap = {p: profile[p]["mu"] for p in profile}
        for p in profile:
            self.w[p].v, self.l[p].v = profile[p]["w"], profile[p]["l"]
            self.s[p].v = profile[p].get("s", profile[p]["l"])
        self.places = [p for p in PLACEMENTS if p in profile]
        self.probe_ratio = probe_ratio
        self.max_workers, self.max_depth, self.ncpu = max_workers, max_depth, ncpu
        self.target, self.dwell, self.probe_every, self.probe_len = target_util, dwell, probe_every, probe_len
        self.shift_cpu, self.shift_gpu, self.min_mem, self.hyst = shift_cpu, shift_gpu, min_mem_mb, hysteresis
        self.cur = None; self.t_switch = -1e9; self.probe = None; self.ref_tel = None
        self.last_probe = {p: -1e9 for p in PLACEMENTS}; self.log = []; self.mask_counts = {}
        self.est_tel = {}; self.tel = {}; self.n_probe = 0; self.n_switch = 0


    def observe(self, req, now):
        if req.dropped or req.cfg is None: return
        p = req.cfg.placement; t = req.t
        self.w[p].add(t["launch"] - t["start"], now); self.l[p].add(t["end"] - t["start"], now)
        if "gpu" in t: self.s[p].add(t["gpu"] - t["start"], now)
        self.est_tel[p] = self.tel


    def mask(self, st):
        allowed = []
        for p in self.places:
            if p == "gpud" and st["tel"].get("mem_avail_mb", 1e9) < self.min_mem:
                self.mask_counts["gpud:memory-headroom"] = self.mask_counts.get("gpud:memory-headroom", 0) + 1
                continue
            allowed.append(p)
        return allowed

    def capacity(self, p, k, c_other):

        k_eff = min(k, self.ncpu * k / (c_other + k))
        mu = min(k_eff / max(self.w[p].v, 1e-4), self.mu_cap[p])
        if self.slot_term: mu = min(mu, min(k + 1, self.max_depth) / max(self.s[p].v, 1e-4))
        return mu

    def stale(self, p, now):
        e = self.est_tel.get(p)
        if e is None: return True
        return (abs(self.tel.get("cpu_other", 0) - e.get("cpu_other", 0)) > self.shift_cpu or
                abs(self.tel.get("gpu_load", 0) - e.get("gpu_load", 0)) > self.shift_gpu or
                now - self.w[p].t > self.probe_every)

    def predict(self, p, k, lam, c_other):
        mu = self.capacity(p, k, c_other); rho = lam / mu
        return mu, (self.l[p].v / (1 - rho) if rho < self.target else float("inf"))

    def __call__(self, st):
        now, self.tel, lam = st["now"], st["tel"], st["lam"]
        c_other = self.tel.get("cpu_other", 0.0)
        if self.cur is None:
            self.cur = Config(min(self.places, key=lambda p: self.l[p].v), 3, 4); self.t_switch = now
            for p in self.places: self.w[p].t = now; self.est_tel[p] = self.tel
        if self.probe and now < self.probe[1]:
            return self.probe[0]
        self.probe = None
        allowed = self.mask(st)
        backlog = st["qlen"] > 4 * self.cur.workers

        if not backlog:
            for p in allowed:

                if (p != self.cur.placement and self.l[p].v <= self.probe_ratio * self.l[self.cur.placement].v
                        and self.stale(p, now)
                        and now - self.last_probe[p] > self.probe_len * 3):
                    self.last_probe[p] = now
                    cfg = Config(p, self.cur.workers, self.cur.depth); self.probe = (cfg, now + self.probe_len)
                    self.log.append((round(now, 2), "probe", cfg.key())); self.n_probe += 1
                    return cfg

        best, best_score = None, None
        for p in allowed:
            for k in range(1, self.max_workers + 1):
                mu, lat = self.predict(p, k, lam, c_other)
                score = (0, lat, k) if lat < float("inf") else (1, -mu, k)
                if best_score is None or score < best_score: best, best_score = Config(p, k, min(k + 1, self.max_depth)), score
        cur_mu, cur_lat = self.predict(self.cur.placement, self.cur.workers, lam, c_other)
        new_lat = best_score[1] if best_score[0] == 0 else float("inf")
        cur_ok = cur_lat < float("inf")
        if cur_ok:
            better = new_lat < (1 - self.hyst) * cur_lat
        else:
            better = best_score[0] == 0 or -best_score[1] > (1 + self.hyst) * cur_mu
        if best != self.cur and better and (now - self.t_switch >= self.dwell or not cur_ok):
            self.log.append((round(now, 2), "switch", self.cur.key(), best.key(), round(lam, 1), round(c_other, 2)))
            self.cur, self.t_switch = best, now; self.n_switch += 1
        return self.cur


class PoliteEdgeAdaRT(EdgeAdaRT):

    name = "edgeadart-polite"

    def __init__(self, profile, slo, beta=0.6, eps=0.01, cpu_busy=1.0, gpu_busy=0.25, **kw):
        super().__init__(profile, slot_term=True, **kw)
        self.slo, self.beta, self.eps, self.cpu_busy, self.gpu_busy = slo, beta, eps, cpu_busy, gpu_busy
        self.c = {p: EMA(0.3) for p in PLACEMENTS}; self.g = {}; self.e = {}
        for p in profile:
            self.c[p].v = profile[p]["c"]; self.g[p] = profile[p]["g"]; self.e[p] = profile[p]["e"]
        self.C = 0.0; self.done_t = []; self.flags = (0, 0)

    def observe(self, req, now):
        super().observe(req, now)
        if not req.dropped: self.done_t.append(now)

    def slot_time(self, p, d):
        return self.w[p].v + d * self.g[p] + self.C

    def capacity(self, p, k, c_other, d=None):
        d = d or min(k + 1, self.max_depth)
        k_eff = min(k, self.ncpu * k / (c_other + k))
        return min(k_eff / max(self.w[p].v, 1e-4), d / max(self.slot_time(p, d), 1e-4), self.mu_cap[p])

    def tail(self, p, k, lam, c_other):

        mu1 = min(k, self.ncpu * k / (c_other + k)) / k / max(self.w[p].v, 1e-4)
        a, slack = lam / mu1, self.beta * self.slo - self.l[p].v
        if a >= k or slack <= 0: return 1.0
        terms = [1.0]
        for i in range(1, k): terms.append(terms[-1] * a / i)
        top = terms[-1] * a / k * k / (k - a)
        return top / (sum(terms) + top) * math.exp(-(k * mu1 - lam) * slack)

    def externality(self, p, lam, pi_cpu, pi_gpu):
        if pi_cpu or pi_gpu:
            return lam * (pi_cpu * self.c[p].v / self.ncpu + pi_gpu * self.g[p])
        return lam * self.e[p] * 1e-3

    def __call__(self, st):
        now, self.tel, lam = st["now"], st["tel"], st["lam"]
        c_other = self.tel.get("cpu_other", 0.0)
        if self.cur is None:
            self.cur = Config(min(self.places, key=lambda p: self.l[p].v), 3, self.max_depth); self.t_switch = now
            for p in self.places: self.w[p].t = now; self.est_tel[p] = self.tel

        self.done_t = [t for t in self.done_t if now - t <= 1.0]
        p0 = self.cur.placement
        if self.probe is None and now - self.t_switch > 1.0 and len(self.done_t) >= 5:
            self.c[p0].add(self.tel.get("cpu_own", 0.0) / len(self.done_t), now)

            self.C = max(0.0, 0.7 * self.C + 0.3 * (self.s[p0].v - self.w[p0].v - self.g[p0]))
        if self.probe and now < self.probe[1]:
            return self.probe[0]
        self.probe = None
        allowed = self.mask(st)
        backlog = st["qlen"] > 4 * self.cur.workers
        if not backlog:
            for p in allowed:
                if (p != p0 and self.l[p].v <= self.probe_ratio * self.l[p0].v and self.stale(p, now)
                        and now - self.last_probe[p] > self.probe_len * 3):
                    self.last_probe[p] = now
                    cfg = Config(p, self.cur.workers, self.cur.depth); self.probe = (cfg, now + self.probe_len)
                    self.log.append((round(now, 2), "probe", cfg.key())); self.n_probe += 1
                    return cfg
        u_ext = self.tel.get("gpu_load", 0.0) - lam * self.g[p0]
        pi_cpu, pi_gpu = int(c_other >= self.cpu_busy), int(u_ext >= self.gpu_busy); self.flags = (pi_cpu, pi_gpu)

        D = self.max_depth

        def evaluate(p, k, eps):
            mu, tail = self.capacity(p, k, c_other, D), self.tail(p, k, lam, c_other)
            ok = tail <= eps and lam / (D / max(self.slot_time(p, D), 1e-4)) < self.target
            return ok, mu, tail, self.externality(p, lam, pi_cpu, pi_gpu)

        best, best_score = None, None
        for p in allowed:
            for k in range(1, self.max_workers + 1):
                ok, mu, tail, ext = evaluate(p, k, self.eps)
                score = (0, ext, k) if ok else (1, tail, -mu, k)
                if best_score is None or score < best_score: best, best_score = Config(p, k, D), score
        cur_ok, cur_mu, cur_tail, cur_ext = evaluate(p0, self.cur.workers, self.eps)
        if cur_ok:
            fewer = (best.placement == p0 and best.workers < self.cur.workers
                     and evaluate(p0, best.workers, self.eps / 2)[0])
            better = best_score[0] == 0 and (best_score[1] < (1 - self.hyst) * cur_ext or fewer)
        else:
            better = best_score[0] == 0 or best_score[1] < (1 - self.hyst) * cur_tail
        if best != self.cur and better and (now - self.t_switch >= self.dwell or not cur_ok):
            self.log.append((round(now, 2), "switch", self.cur.key(), best.key(), round(lam, 1), round(c_other, 2), self.flags))
            self.cur, self.t_switch = best, now; self.n_switch += 1
        return self.cur


COND = {(0, 0): "nominal", (1, 0): "cpu4", (0, 1): "gpu1", (1, 1): "cpu4gpu1"}


class ProfilePolite:

    name = "edgeadart-profile"
    cond = COND

    def __init__(self, cells, sat, g, slo, loads=(0.35, 0.6, 0.8), max_depth=6, tol=0.005, margin=0.1, cpu_busy=1.0,
                 gpu_busy=0.15, dwell=3.0, miss_hi=0.02, relax=10.0, tau=2.0, period=0.25):
        self.period, self.relax, self.tau, self.res = period, relax, tau, None
        self.sat, self.g, self.slo, self.loads, self.margin = sat, g, slo, loads, margin
        self.cpu_busy, self.gpu_busy, self.dwell, self.miss_hi = cpu_busy, gpu_busy, dwell, miss_hi
        self.polite, self.greedy = {}, {}
        for (cond, L), cell in cells.items():
            up = cells.get((cond, next((x for x in loads if x > L), L)), cell)
            head = lambda r: round(up[r["cfg"]]["miss"], 3) if r["cfg"] in up else 1.0
            best = min(r["miss"] for r in cell.values())
            ok = [r for r in cell.values() if r["miss"] <= best + tol]
            deep = [r for r in ok if r["depth"] == max_depth] or ok
            self.polite[(cond, L)] = Config(*_parts(min(deep, key=lambda r: (r["workers"], head(r), r["p95"] or 1e9))["cfg"]))
            self.greedy[(cond, L)] = [Config(*_parts(r["cfg"])) for r in
                                      sorted(cell.values(), key=lambda r: (round(r["miss"], 3), head(r), r["p95"] or 1e9))]
        self.cur, self.state, self.pend, self.bad = None, None, {}, {}
        self.t_cfg, self.t_miss = -1e9, -1e9; self.done = []; self.log = []; self.n_switch = 0

    def observe(self, req, now):
        self.done.append((now, req.dropped or req.t["end"] - req.t_arrive > self.slo))

    def _detect(self, st):
        tel, lam = st["tel"], st["lam"]
        p = self.cur.placement if self.cur else "gpud"
        cpu = tel.get("cpu_other", 0.0) >= self.cpu_busy

        res = tel.get("gpu_load", 0.0) - lam * self.g.get(p, 0.0)
        self.res = res if self.res is None else self.res + self.period / self.tau * (res - self.res)
        gpu = self.res >= self.gpu_busy
        level = next((i for i, L in enumerate(self.loads) if lam <= L * self.sat * (1 + self.margin)), len(self.loads) - 1)
        return int(cpu), int(gpu), level

    def _step(self, dim, cur, obs, now):

        if obs == cur:
            self.pend[dim] = 0; return cur
        n = self.pend.get(dim, 0) + 1; self.pend[dim] = n
        if n >= (2 if obs > cur else self.dwell / self.period):
            self.log.append((round(now, 2), dim, cur, obs)); self.pend[dim] = 0
            return obs
        return cur

    def __call__(self, st):
        now = st["now"]
        self.done = [(t, m) for t, m in self.done if now - t <= 1.0 and t >= self.t_cfg]
        obs = self._detect(st)
        if self.state is None: self.state = obs
        self.state = tuple(self._step(dim, c, o, now) for dim, c, o in zip(("cpu", "gpu", "level"), self.state, obs))
        cell = (self.cond[self.state[:2]], self.loads[self.state[2]])
        miss = sum(m for _, m in self.done) / len(self.done) if len(self.done) >= 20 else 0.0
        if miss > 0: self.t_miss = now

        if miss > self.miss_hi and self.cur is not None and now - self.t_cfg >= 1.0:
            self.bad.setdefault(cell, {})[self.cur.key()] = now
            self.log.append((round(now, 2), "bad", cell, self.cur.key(), round(miss, 3)))
        for c in list(self.bad):
            if (c == cell and now - self.t_miss >= self.relax or
                    c != cell and now - max(self.bad[c].values()) >= self.relax):
                self.log.append((round(now, 2), "relax", c)); del self.bad[c]
        bad = self.bad.get(cell, {})
        cfg = (self.polite[cell] if self.polite[cell].key() not in bad else
               next((c for c in self.greedy[cell] if c.key() not in bad), self.greedy[cell][0]))
        if cfg != self.cur:
            self.log.append((round(now, 2), "switch", self.cur.key() if self.cur else None, cfg.key()))
            self.cur = cfg; self.n_switch += 1; self.t_cfg = now
        return self.cur


class ProfilePoliteTyped(ProfilePolite):

    name = "edgeadart-typed"
    cond = {(0, 0): "nominal", (1, 0): "cpu4", (0, 1): "lat_gpu", (1, 1): "cpu4gpu1", (0, 2): "gpu1", (1, 2): "cpu4gpu1"}

    def __init__(self, cells, sat, g, slo, tol=0.005, res_hi=0.36, tot_hi=0.9, **kw):
        super().__init__(cells, sat, g, slo, tol=tol, **kw)
        self.res_hi, self.tot_hi, self.tot = res_hi, tot_hi, None
        for (cond, L), cell in cells.items():
            if cond != "lat_gpu": continue
            best = min(r["miss"] for r in cell.values())
            ok = [r for r in cell.values() if r["miss"] <= best + tol and r.get("ct_p99") is not None]
            if ok: self.polite[(cond, L)] = Config(*_parts(min(ok, key=lambda r: (r["ct_p99"], r["workers"], -r["depth"]))["cfg"]))

    def _detect(self, st):
        cpu, gpu, level = super()._detect(st)
        tot = st["tel"].get("gpu_load", 0.0)
        self.tot = tot if self.tot is None else self.tot + self.period / self.tau * (tot - self.tot)
        if gpu and (self.res >= self.res_hi or self.tot >= self.tot_hi): gpu = 2
        return cpu, gpu, level


class ProfilePoliteTypedPF(ProfilePoliteTyped):

    name = "edgeadart-typed-pf"

    def __init__(self, cells, sat, g, slo, tol=0.005, **kw):
        super().__init__(cells, sat, g, slo, tol=tol, **kw)
        for (cond, L), cell in cells.items():
            if cond != "lat_gpu": continue
            best = min(r["miss"] for r in cell.values())
            ok = sorted((r for r in cell.values() if r["miss"] <= best + tol and r.get("ct_p99") is not None),
                        key=lambda r: (r["ct_p99"], r["workers"], -r["depth"]))
            first = [Config(*_parts(r["cfg"])) for r in ok]
            self.greedy[(cond, L)] = first + [c for c in self.greedy[(cond, L)] if c not in first]


def _parts(key):
    p, w, d = key.split("-")
    return p, int(w[1:]), int(d[1:])


class Gradient2:

    name = "gradient2"

    def __init__(self, placement, init=3, lo=1, hi=6, smoothing=0.2, tol=1.5, window=600, queue=1):
        self.p, self.limit, self.lo, self.hi, self.sm, self.tol, self.q = placement, float(init), lo, hi, smoothing, tol, queue
        self.alpha = 2.0 / (window + 1); self.long = None; self.inflight = 0; self.log = []; self.n_switch = 0

    def observe(self, req, now):
        if req.dropped or req.cfg is None: return
        rtt = req.t["end"] - req.t["start"]
        self.long = rtt if self.long is None else (1 - self.alpha) * self.long + self.alpha * rtt
        if self.long / rtt > 2: self.long *= 0.95
        if self.inflight < self.limit / 2: return
        grad = max(0.5, min(1.0, self.tol * self.long / rtt))
        new = self.limit * grad + self.q
        self.limit = max(self.lo, min(self.hi, self.limit * (1 - self.sm) + new * self.sm))

    def __call__(self, st):
        self.inflight = st.get("inflight", st["qlen"])
        d = int(round(self.limit)); cfg = Config(self.p, min(d, 5), d)
        return cfg
