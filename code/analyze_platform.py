import collections, glob, gzip, json, os, re, sys
import numpy as np

R = os.path.join(os.path.dirname(__file__), "results"); T = os.path.join(os.path.dirname(__file__), "traces")
CPU_MAX, GPU_MAX = 1728.0, 1020.0
RAILS = ("power_w", "p_cpu_gpu_cv_w", "p_soc_w")


def _f(x): return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


def tel_stats(tel, dt=0.1):

    if not tel: return {}
    col = lambda k: np.array([s[k] for s in tel if s.get(k) is not None], float)
    t = np.array([s["t"] for s in tel if s.get("t") is not None], float)
    span = float(t[-1] - t[0]) if len(t) == len(tel) and len(t) > 1 else len(tel) * dt
    integ = lambda k: float(np.trapezoid([s[k] for s in tel], t)) if len(t) == len(tel) > 1 and all(s.get(k) is not None for s in tel) else None
    out = dict(seconds=span, rate_hz=len(tel) / span if span else None)
    for k in ("temp_c", "temp_cpu", "temp_gpu", "temp_soc"):
        v = col(k)
        if len(v): out[k] = dict(start=_f(v[:10].mean()), end=_f(v[-10:].mean()), mean=_f(v.mean()), max=_f(v.max()),
                                 rise=_f(v[-10:].mean() - v[:10].mean()))
    for k in RAILS:
        v = col(k)
        if len(v): out[k] = dict(mean=_f(v.mean()), p95=_f(np.percentile(v, 95)), max=_f(v.max()), energy_j=_f(integ(k) if integ(k) is not None else v.sum() * dt))
    for k in ("mem_used_mb", "mem_avail_mb", "rss_mb"):
        v = col(k)
        if len(v): out[k] = dict(mean=_f(v.mean()), max=_f(v.max()), min=_f(v.min()))
    for k, mx in (("cpu_mhz", CPU_MAX), ("cpu4_mhz", CPU_MAX), ("gpu_mhz", GPU_MAX)):
        v = col(k)
        if len(v): out[k] = dict(mean=_f(v.mean()), frac_below_max=_f(np.mean(v < mx - 1)))
    for k in ("fan_pwm", "fan_rpm", "gpu_load", "cpu_own", "cpu_other"):
        v = col(k)
        if len(v): out[k] = dict(mean=_f(v.mean()), max=_f(v.max()))
    for k in ("throttle", "clk_cap"):
        v = col(k)
        if len(v): out[k] = dict(frac_active=_f(np.mean(v > 0)), max=_f(v.max()))
    v = col("oc_events")
    if len(v) > 1: out["oc_events_per_s"] = _f((v[-1] - v[0]) / span)
    return out


def part_charac():
    res = {}
    for f in sorted(glob.glob(f"{R}/charac_*.jsonl")):
        rows = [json.loads(l) for l in open(f)]; m = rows[0]["model"]
        g = collections.defaultdict(list)
        for r in rows: g[(r["cond"], r["placement"])].append(r)
        res[m] = {}
        for (cond, p), rs in sorted(g.items()):
            ok = [r for r in rs if r["miss"] < 0.05 and r["thr"] > 0]
            pick = lambda k: [r[k] for r in rs if r.get(k) is not None]
            res[m].setdefault(cond, {})[p] = dict(
                power_mean=_f(np.mean(pick("power"))), power_max=_f(np.max(pick("power"))),

                mj_per_req=_f(np.median([r["power"] / r["thr"] * 1e3 for r in ok])) if ok else None,
                temp_mean=_f(np.mean(pick("temp_c"))), temp_max=_f(np.max(pick("temp_c"))),
                mem_avail_min=_f(np.min(pick("mem_avail_mb"))),
                p_cpu_gpu_cv=_f(np.mean(pick("p_cpu_gpu_cv_w"))) if pick("p_cpu_gpu_cv_w") else None,
                p_soc=_f(np.mean(pick("p_soc_w"))) if pick("p_soc_w") else None)

        x = np.array([r["temp_c"] for r in rows if r.get("temp_c") and r.get("l")])
        y = np.array([r["l"] for r in rows if r.get("temp_c") and r.get("l")])
        res[m]["_temp_span"] = [_f(x.min()), _f(x.max())] if len(x) else None
    return res


def part_scenario(tdir=T):
    groups = collections.defaultdict(list)
    for p in sorted(glob.glob(f"{tdir}/*_s[0-9]*.json.gz")):
        mm = re.match(r"(.+)_([a-z0-9\-]+)_s(\d+)\.json\.gz$", os.path.basename(p))
        if not mm or mm.group(1).startswith(("smoke", "thermal")): continue
        tr = json.load(gzip.open(p, "rt")); t0 = tr["bounds"][1][1]
        tel = [s for s in tr["telemetry"] if s["t"] >= t0]
        st = tel_stats(tel); n_ok = sum(1 for r in tr["records"] if not r["dropped"])
        st["mj_per_req"] = _f(st["power_w"]["energy_j"] / max(n_ok, 1) * 1e3) if "power_w" in st else None
        st["tj_start"] = tr.get("tj_start"); st["cooldown_s"] = tr.get("cooldown_s")
        st["engine_device_mb"] = tr.get("engine_device_mb")

        bnds = [b for _, b in tr["bounds"][1:]] + [tr["duration"]]
        st["per_phase"] = []
        for i in range(len(bnds) - 1):
            ts = [s for s in tel if bnds[i] <= s["t"] < bnds[i + 1]]
            st["per_phase"].append(dict(power=_f(np.mean([s["power_w"] for s in ts])) if ts else None,
                                        temp=_f(np.mean([s["temp_c"] for s in ts])) if ts else None,
                                        mem_used=_f(np.mean([s.get("mem_used_mb") or 0 for s in ts])) if ts else None))
        groups[(mm.group(1), mm.group(2))].append(st)
    res = {}
    for (m, rt), sts in sorted(groups.items()):
        agg = lambda f: (_f(np.mean([f(s) for s in sts])), _f(np.std([f(s) for s in sts])))
        g = lambda *ks: (lambda s: _dig(s, ks))
        res.setdefault(m, {})[rt] = dict(
            seeds=len(sts), power_mean=agg(g("power_w", "mean")), power_p95=agg(g("power_w", "p95")),
            p_cpu_gpu_cv=agg(g("p_cpu_gpu_cv_w", "mean")), p_soc=agg(g("p_soc_w", "mean")),
            mj_per_req=agg(g("mj_per_req")), tj_mean=agg(g("temp_c", "mean")), tj_max=agg(g("temp_c", "max")),
            tj_rise=agg(g("temp_c", "rise")), tj_start=agg(g("tj_start")), gpu_temp_max=agg(g("temp_gpu", "max")),
            fan_rpm=agg(g("fan_rpm", "mean")), throttle_frac=agg(g("throttle", "frac_active")),
            clkcap_frac=agg(g("clk_cap", "frac_active")), gpu_mhz=agg(g("gpu_mhz", "mean")),
            cpu_mhz_below=agg(g("cpu_mhz", "frac_below_max")), mem_used_mean=agg(g("mem_used_mb", "mean")),
            mem_used_max=agg(g("mem_used_mb", "max")), mem_avail_min=agg(g("mem_avail_mb", "min")),
            rss_max=agg(g("rss_mb", "max")), cpu_own=agg(g("cpu_own", "mean")), oc_per_s=agg(g("oc_events_per_s")),
            per_phase_power=[_f(np.mean([s["per_phase"][i]["power"] for s in sts])) for i in range(len(sts[0]["per_phase"]))],
            per_phase_temp=[_f(np.mean([s["per_phase"][i]["temp"] for s in sts])) for i in range(len(sts[0]["per_phase"]))])
    return res


def _dig(d, ks):
    for k in ks:
        d = d.get(k) if isinstance(d, dict) else None
        if d is None: return np.nan
    return d


def part_memory():
    res = {}
    for l in open(f"{R}/memory.jsonl"):
        r = json.loads(l); d = lambda a, b, k="used_mb": _f(r[b][k] - r[a][k])
        res.setdefault(r["model"], {})[r["runtime"]] = dict(
            context_mb=d("base", "context"), engine_mb=d("context", "engine"), runtime_mb=d("after_load", "runtime_snap"),
            steady_extra_mb=d("runtime_snap", "steady"), total_mb=d("base", "steady"), rss_steady_mb=_f(r["steady"]["rss_mb"]),
            engine_file_mb=r["engine_file_mb"], engine_device_mb=r["engine_device_mb"])
    return res


def part_thermal():
    from scipy.stats import spearmanr
    res = {}
    for f in sorted(glob.glob(f"{T}/thermal_*.json.gz")):
        tr = json.load(gzip.open(f, "rt")); m = tr["model"]; out = dict(cfg=tr["cfg"], sat=tr["sat"])
        out["idle_pre"] = tel_stats(tr["idle_pre"]); out["idle_post"] = tel_stats(tr["idle_post"])
        post = np.array([s["temp_c"] for s in tr["idle_post"]]); t = np.array([s["t"] for s in tr["idle_post"]]); t = t - t[0]
        tgt = post[-30:].mean() + (post[:10].mean() - post[-30:].mean()) / np.e
        out["cooldown_tau_s"] = _f(t[np.argmax(post <= tgt)]) if np.any(post <= tgt) else None
        for name in ("soak", "soak_intf"):
            s = tr[name]; t0 = s["bounds"][1][1]; tel = [x for x in s["telemetry"] if x["t"] >= t0]
            st = tel_stats(tel); recs = s["records"]; slo = s["slo"]
            temp = np.array([x["temp_c"] for x in tel]); tt = np.array([x["t"] for x in tel])

            tgt = temp[:10].mean() + (temp[-100:].mean() - temp[:10].mean()) * (1 - 1 / np.e)
            st["heat_tau_s"] = _f(tt[np.argmax(temp >= tgt)] - tt[0]) if np.any(temp >= tgt) else None

            win = []
            for a in np.arange(tt[0], tt[-1] - 30, 30):
                rs = [r for r in recs if a <= r["arrive"] < a + 30]; ok = [r["lat"] * 1e3 for r in rs if not r["dropped"]]
                ts = [x for x in tel if a <= x["t"] < a + 30]
                if len(ok) < 20: continue
                win.append(dict(t=_f(a - tt[0]), temp=_f(np.mean([x["temp_c"] for x in ts])),
                                gpu_mhz=_f(np.mean([x["gpu_mhz"] for x in ts])), power=_f(np.mean([x["power_w"] for x in ts])),
                                fan=_f(np.mean([x.get("fan_rpm") or 0 for x in ts])), p50=_f(np.percentile(ok, 50)),
                                p95=_f(np.percentile(ok, 95)),
                                miss=_f(np.mean([r["dropped"] or r["lat"] > slo for r in rs]))))
            st["windows"] = win
            if len(win) > 5:
                rho, pv = spearmanr([w["temp"] for w in win], [w["p50"] for w in win])
                st["spearman_temp_p50"] = dict(rho=_f(rho), p=_f(pv))
                first, last = win[:4], win[-4:]
                st["p50_first2min"] = _f(np.mean([w["p50"] for w in first])); st["p50_last2min"] = _f(np.mean([w["p50"] for w in last]))
                st["p95_first2min"] = _f(np.mean([w["p95"] for w in first])); st["p95_last2min"] = _f(np.mean([w["p95"] for w in last]))
            out[name] = st
        res[m] = out
    return res


if __name__ == "__main__":
    parts = sys.argv[1:] or ["charac", "scenario", "memory", "thermal"]
    for spec in parts:
        p, _, tdir = spec.partition(":")
        try:
            r = globals()[f"part_{p}"](*([tdir] if tdir else []))
        except FileNotFoundError as e:
            print(p, "skipped:", e); continue
        name = p + (f"_{os.path.basename(tdir.rstrip('/'))}" if tdir else "")
        json.dump(r, open(f"{R}/platform_{name}.json", "w"), indent=1)
        print(p, "->", f"results/platform_{name}.json", f"({len(r)} models)")
