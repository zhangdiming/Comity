import bisect, collections, glob, gzip, json, os, sys
import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
TDIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "traces_yield")
PERIODIC, RELAX = (1, 3, 5, 6, 8), 10.0

if __name__ == "__main__":
    share = collections.defaultdict(collections.Counter); fbs = []
    for f in sorted(glob.glob(f"{TDIR}/*_announced-yield_s*.json.gz")):
        tr = json.load(gzip.open(f)); ctl = tr["ctl"]; ev = tr["ctl_events"]; b = dict(tr["bounds"])

        off = next(e[0] for e in ev if e[1] == "announced" and e[2].endswith("-y")) - next(c[0] for c in ctl if c[2].endswith("-y"))
        ev = [(e[0] - off, *e[1:]) for e in ev]; te = [e[0] for e in ev]
        recs = tr["records"]; arr = np.array([r["arrive"] for r in recs]); end = arr + np.array([r["lat"] for r in recs])
        late = np.array([r["dropped"] or r["lat"] > tr["slo"] for r in recs])
        for ph in PERIODIC:
            t1 = b.get(ph + 1, tr["duration"]); P = tr["phases"][ph]
            tf = t1 - len(tr["ct_lat"][str(ph)]["lat_ms"]) / float(P["gpulat"].split(":")[1])
            for t, _, cfg, *_ in ctl:
                if not tf <= t < t1: continue
                past = ev[:bisect.bisect_right(te, t + 0.005)]
                mode = next((e[1] for e in reversed(past) if e[1] in ("announced", "inner")), "inner")
                t_fb = max((e[0] for e in past if e[1] == "fallback"), default=-1e9)
                k = ("yielding" if cfg.endswith("-y") else "not yielding") if mode == "announced" else \
                    "hold" if t < t_fb + RELAX else "before"
                share[ph][k] += 1; share["all"][k] += 1
        t_ann = None
        for e in ev:
            if e[1] == "announced": t_ann = e[0]
            if e[1] == "fallback":
                sel = (end <= e[0]) & (end > e[0] - 1.0) & (arr >= t_ann)
                fbs.append(dict(model=tr["args"]["model"], late=int(late[sel].sum()), n=int(sel.sum()),
                                since=round(e[0] - t_ann, 2), phase=max(p for p, t0 in tr["bounds"] if t0 <= e[0])))
    X = dict(share={str(ph): {k: v / sum(c.values()) for k, v in c.items()} for ph, c in share.items()},
             fallbacks=dict(n=len(fbs), late_1_2=sum(x["late"] <= 2 for x in fbs), first_check=sum(x["since"] <= 1.01 for x in fbs),
                            n_completed_median=float(np.median([x["n"] for x in fbs])),
                            late_counts=dict(sorted(collections.Counter(x["late"] for x in fbs).items())),
                            per_phase=dict(sorted(collections.Counter(x["phase"] for x in fbs).items()))))
    json.dump(X, open(f"{R}/y2_loss_exploratory.json", "w"), indent=1)
    print(json.dumps(X, indent=1))
