import bisect, collections, glob, gzip, json, os, sys
import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
TDIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "traces_yield3")
PERIODIC, RELAX = (1, 3, 5, 6, 8), 10.0


def gmode(r):
    return next((k[2:] for k in r["stages"] if k.startswith("m_")), "off")


def analyse(rt):
    share = collections.defaultdict(collections.Counter); fbs = []
    for f in sorted(glob.glob(f"{TDIR}/*_{rt}_s*.json.gz")):
        tr = json.load(gzip.open(f)); b = dict(tr["bounds"]); ctl = tr["ctl"]; tc = [c[0] for c in ctl]
        phs = sorted(int(k) for k in tr["ct_lat"]); t_abs0 = tr["ct_rel"][0]["t0"] - b[phs[0]]
        ev = [(e[0] - t_abs0, *e[1:]) for e in tr["ctl_events"]]; te = [e[0] for e in ev]
        recs = tr["records"]; arr = np.array([r["arrive"] for r in recs]); end = arr + np.array([r["lat"] for r in recs])
        late = np.array([r["dropped"] or r["lat"] > tr["slo"] for r in recs])
        g0 = np.array([r["arrive"] + r["stages"].get("gate0", np.nan) for r in recs]); gm = [gmode(r) for r in recs]
        order = np.argsort(np.nan_to_num(g0, nan=-1)); g0s = g0[order]
        for ph, cr in zip(phs, tr["ct_rel"]):
            for x in cr["rel"]:
                t = b[ph] + x; i = bisect.bisect_right(tc, t) - 1; cfg = ctl[i][2] if i >= 0 else ""
                past = ev[:bisect.bisect_right(te, t)]
                mode = next((e[1] for e in reversed(past) if e[1] in ("announced", "inner")), "inner")
                t_fb = max((e[0] for e in past if e[1] == "fallback"), default=-1e9)
                if cfg.endswith("-y"):
                    j = bisect.bisect_right(g0s, t) - 1; k = gm[order[j]] if j >= 0 else "off"
                    k = k if k in ("predict", "react") else "yield-off"
                elif mode == "announced": k = "not yielding"
                elif t < t_fb + RELAX: k = "hold"
                else: k = "other"
                share[ph][k] += 1; share["all"][k] += 1
        t_ann = None
        for e in ev:
            if e[1] == "announced": t_ann = e[0]
            if e[1] == "fallback":
                sel = (end <= e[0]) & (end > e[0] - 1.0) & (arr >= t_ann)
                hold = (arr >= e[0]) & (arr < e[0] + RELAX)
                modes = collections.Counter(gm[i] for i in np.flatnonzero(sel))
                nxt = next((x for x in ev[ev.index(e) + 1:] if x[1] == "inner"), None)
                lw = [(recs[i]["stages"].get("gate", 0.0) - recs[i]["stages"].get("gate0", 0.0)) / tr["slo"]
                      for i in np.flatnonzero(sel & late)]
                lq = [recs[i]["stages"].get("start", recs[i]["stages"].get("deq", 0.0)) / tr["slo"] for i in np.flatnonzero(sel & late)]
                fbs.append(dict(model=tr["args"]["model"], phase=max(p for p, t0 in tr["bounds"] if t0 <= e[0]), cfg=e[2],
                                late=int(late[sel].sum()), n=int(sel.sum()), since=round(e[0] - t_ann, 2),
                                modes=dict(modes), hold_miss=float(late[hold].mean()) if hold.any() else None,
                                before_miss=float(late[sel].mean()) if sel.any() else None,
                                inner_same=bool(nxt and nxt[2] == e[2].replace("-y", "")), late_gate_wait=lw, late_queue=lq,
                                per_second={s: [int(late[(arr >= e[0] + s) & (arr < e[0] + s + 1)].sum()),
                                                int(((arr >= e[0] + s) & (arr < e[0] + s + 1)).sum())] for s in range(-3, 10)}))
    return share, fbs


if __name__ == "__main__":
    X = {}
    for rt in ("announced2-yield", "announced2", "announced-yield"):
        share, fbs = analyse(rt)
        dom = lambda x: max(x["modes"], key=x["modes"].get) if x["modes"] else "none"
        X[rt] = dict(share={str(ph): {k: round(v / sum(c.values()), 3) for k, v in sorted(c.items())} for ph, c in share.items()},
                     fallbacks=dict(n=len(fbs), per_phase=dict(sorted(collections.Counter(x["phase"] for x in fbs).items())),
                                    yielding_cfg=sum(x["cfg"].endswith("-y") for x in fbs),
                                    dominant_mode=dict(collections.Counter(dom(x) for x in fbs)),
                                    dominant_mode_per_phase={str(p): dict(collections.Counter(dom(x) for x in fbs if x["phase"] == p)) for p in PERIODIC},
                                    late_median=float(np.median([x["late"] for x in fbs])) if fbs else None,
                                    before_miss_median=float(np.median([x["before_miss"] for x in fbs if x["before_miss"] is not None])) if fbs else None,
                                    hold_miss_median=float(np.median([x["hold_miss"] for x in fbs if x["hold_miss"] is not None])) if fbs else None,
                                    per_model=dict(collections.Counter(x["model"] for x in fbs)),
                                    since_announced_quartiles=[float(q) for q in np.percentile([x["since"] for x in fbs], [25, 50, 75])] if fbs else None,
                                    inner_same_cfg=sum(x["inner_same"] for x in fbs),
                                    late_gate_wait_slo_p50_p90=[float(q) for q in np.percentile(sum((x["late_gate_wait"] for x in fbs), []), [50, 90])] if fbs else None,
                                    late_queue_slo_p50_p90=[float(q) for q in np.percentile(sum((x["late_queue"] for x in fbs), []), [50, 90])] if fbs else None,
                                    miss_per_second={s: round(sum(x["per_second"][s][0] for x in fbs) / max(1, sum(x["per_second"][s][1] for x in fbs)), 4)
                                                     for s in range(-3, 10)} if fbs else None),
                     records=[{k: v for k, v in x.items() if k not in ("late_gate_wait", "late_queue")} for x in fbs])
    json.dump(X, open(f"{R}/y3_loss_exploratory.json", "w"), indent=1)
    for rt, d in X.items():
        print(rt, json.dumps(d["share"]["all"]), json.dumps({k: v for k, v in d["fallbacks"].items()}))
        for ph in PERIODIC: print("  ", ph, json.dumps(d["share"][str(ph)]))
