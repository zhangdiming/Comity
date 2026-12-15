import bisect, collections, glob, gzip, json, os, sys
import numpy as np
from analyze_r4 import phase_rows

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
TDIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "traces_yield3")
PH = (1, 3, 6, 8)
DROPS = (("hold",), ("hold", "backlog"), ("yield-overrun",), ("yield-react-overlap",), ("start",))


def load(f):
    tr = json.load(gzip.open(f)); b = dict(tr["bounds"]); phs = sorted(int(k) for k in tr["ct_lat"])
    t_abs0 = tr["ct_rel"][0]["t0"] - b[phs[0]]
    ev = [(e[0] - t_abs0, *e[1:]) for e in tr["ctl_events"] if len(e) > 1]
    return tr, b, phs, ev


def classes(tr, b, ph, rel, lat, ev):
    ctl = tr["ctl"]; tc = [c[0] for c in ctl]; te = [e[0] for e in ev]; fbt = [e[0] for e in ev if e[1] == "fallback"]
    iv = sorted((r["arrive"] + r["stages"]["gate"], r["arrive"] + r["stages"]["gpu"], next((k[2:] for k in r["stages"] if k.startswith("m_")), "off"))
                for r in tr["records"] if not r["dropped"] and "gate" in r["stages"] and "gpu" in r["stages"])
    st = [x[0] for x in iv]; J = np.nanpercentile(lat, 25) / 1000; out = []
    for t, l in zip(rel, lat):
        i = bisect.bisect_right(tc, t) - 1; cfg = ctl[i][2] if i >= 0 else ""
        past = ev[:bisect.bisect_right(te, t)]
        mode = next((e[1] for e in reversed(past) if e[1] in ("announced", "inner")), "inner")
        tfb = max((e[0] for e in past if e[1] == "fallback"), default=-1e9)
        if any(-2 <= t - x <= 2 for x in fbt): k = "backlog"
        elif cfg.endswith("-y"):
            k = "yield-clean"
            if np.isfinite(l):
                e = t + l / 1000; j = bisect.bisect_left(st, e); ov = [x for x in iv[max(0, j - 40):j] if x[1] > t and x[0] < e]
                if any(m == "react" for *_, m in ov): k = "yield-react-overlap"
                elif any(m == "predict" and s0 >= t + J for s0, _, m in ov): k = "yield-overrun"
                elif ov: k = "yield-other-overlap"
        elif mode == "announced": k = "announced-off"
        elif t < tfb + 10: k = "hold"
        else: k = "start" if t - b[ph] < 3 else "other"
        out.append(k)
    return np.array(out)


if __name__ == "__main__":
    X = {}; rng = np.random.default_rng(0)
    for rt in ("announced2-yield", "announced2"):
        allc, top = collections.Counter(), collections.Counter(); P = collections.defaultdict(list)
        since = collections.defaultdict(list); since_top = collections.Counter(); ntop = 0
        around = collections.defaultdict(list); base, cf, base5, cf5 = [], [], [], []
        for f in sorted(glob.glob(f"{TDIR}/*_{rt}_s*.json.gz")):
            tr, b, phs, ev = load(f); prow = {r["phase"]: r for r in phase_rows(f)[0] if r.get("ct_p99") is not None}
            for ph, cr in zip(phs, tr["ct_rel"]):
                lat = np.array([np.nan if x is None else x for x in tr["ct_lat"][str(ph)]["lat_ms"]], float); ok = np.isfinite(lat)
                if ok.sum() < 50: continue
                rel = np.array([b[ph] + x for x in cr["rel"]]); q = np.nanpercentile(lat, 99); med = np.nanmedian(lat)
                ty = next((x[0] for x in tr["ctl"] if x[1] == ph and x[0] >= rel[0] - 0.25 and x[2].endswith("-y")), None)
                if ph in prow:
                    pre = (rel < ty) & ok if ty is not None else np.zeros_like(ok); post = (rel >= ty) & (rel < ty + 5) & ok if ty is not None else pre
                    base5.append(prow[ph]["ct_p99"])
                    if ty is None or not post.sum(): cf5.append(prow[ph]["ct_p99"])
                    else: cf5.append(float(np.mean([np.nanpercentile(np.where(pre, rng.choice(lat[post], len(lat)), lat), 99) * prow[ph]["ct_p99"] / q
                                                    for _ in range(20)])))
                if ph not in PH: continue
                c = classes(tr, b, ph, rel, lat, ev); allc.update(c[ok]); top.update(c[ok & (lat >= q)])
                P["all"].append(q)
                for d in DROPS:
                    m = ok & ~np.isin(c, d); P["-".join(d)].append(np.nanpercentile(lat[m], 99) if m.sum() > 50 else q)
                s = rel - rel[0]
                for lo, hi in ((0, .25), (.25, .5), (.5, 1), (1, 2), (2, 5), (5, 99)):
                    m = ok & (s >= lo) & (s < hi); since[f"{lo}-{hi}"] += list(lat[m] / med); since_top[f"{lo}-{hi}"] += int((m & (lat >= q)).sum())
                ntop += int((ok & (lat >= q)).sum())
                if ty is not None:
                    for t, l in zip(rel, lat):
                        k = int(np.floor((t - ty) / 0.1))
                        if -5 <= k < 10 and np.isfinite(l): around[k].append(l / med)
                if ph in prow:
                    base.append(prow[ph]["ct_p99"])
                    pre = (rel < ty) & ok if ty is not None else np.zeros_like(ok); post = (rel >= ty) & (rel < ty + 5) & ok if ty is not None else pre
                    if ty is None or not post.sum(): cf.append(prow[ph]["ct_p99"]); continue
                    v = []
                    for _ in range(20):
                        x = lat.copy(); x[pre] = rng.choice(lat[post], pre.sum()); v.append(np.nanpercentile(x, 99) * prow[ph]["ct_p99"] / q)
                    cf.append(float(np.mean(v)))
        A, T = sum(allc.values()), sum(top.values())
        X[rt] = dict(share_jobs={k: round(v / A, 4) for k, v in sorted(allc.items())},
                     share_top1={k: round(v / T, 4) for k, v in sorted(top.items())},
                     p99_ms_mean=float(np.mean(P["all"])),
                     p99_ms_without={k: float(np.mean(v)) for k, v in P.items() if k != "all"},
                     since_first_job={k: dict(n=len(v), mean=float(np.mean(v)), p90=float(np.percentile(v, 90)), top_share=since_top[k] / ntop)
                                      for k, v in since.items()},
                     around_takeover={f"{k / 10:.1f}": dict(n=len(v), mean=float(np.mean(v)), p90=float(np.percentile(v, 90)))
                                      for k, v in sorted(around.items())},
                     counterfactual_pre_takeover=dict(p99_rel=float(np.mean(base)) if base else None,
                                                      if_pre_like_post=float(np.mean(cf)) if cf else None, n=len(base),
                                                      all_periodic=dict(p99_rel=float(np.mean(base5)), if_pre_like_post=float(np.mean(cf5)), n=len(base5))))
    json.dump(X, open(f"{R}/y3_tail_exploratory.json", "w"), indent=1)
    for rt, d in X.items():
        print(rt, json.dumps({k: d[k] for k in ("share_jobs", "share_top1", "p99_ms_mean", "p99_ms_without", "counterfactual_pre_takeover")}))
