import collections, glob, gzip, json, os, sys
import numpy as np


def truth(P, typed):
    gpu = 2 if P.get("gpu") else 1 if P.get("gpulat") else 0
    if not typed: gpu = min(gpu, 1)
    return int(bool(P.get("cpu"))), gpu


def cond_name(P):
    return (P.get("lat") or "lat_gpu") if P.get("gpulat") else "lat_cpu" if P.get("cpulat") else \
        "".join(f"{k}{P[k]}" for k in ("cpu", "gpu", "mem") if P.get(k)) or "nominal"


def detected(tr):

    ev, ticks = tr["ctl_events"], tr["ctl"]
    off = ev[0][0] - ticks[0][0]
    ch = {d: sorted((e[0] - off, e[3]) for e in ev if e[1] == d) for d in ("cpu", "gpu")}
    init = {d: next((e[2] for e in ev if e[1] == d), 0) for d in ("cpu", "gpu")}
    out = []
    for t, *_ in ticks:
        s = tuple(next((v for tc, v in reversed(ch[d]) if tc <= t + 1e-6), init[d]) for d in ("cpu", "gpu"))
        out.append((t, s))
    return out


if __name__ == "__main__":
    tdir = sys.argv[1]; rts = sys.argv[2:] or ["edgeadart", "edgeadart-typed"]
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    for rt in rts:
        for f in sorted(glob.glob(f"{tdir}/*_{rt}_s*.json.gz")):
            tr = json.load(gzip.open(f)); typed = "typed" in rt
            starts = [b for p, b in tr["bounds"] if p >= 0]; ends = starts[1:] + [tr["duration"]]
            det = detected(tr)
            for ph, (t0, t1) in enumerate(zip(starts, ends)):
                P = tr["phases"][ph]; want = truth(P, typed)
                ok = lambda s: s[0] == want[0] and (s[1] == want[1] or typed and want[0] and want[1] and s[1] > 0)
                xs = [(t - t0, ok(s)) for t, s in det if t0 <= t < t1]
                if not xs: continue
                first = next((dt for dt, o in xs if o), None)
                acc[rt][cond_name(P)].append(dict(all=np.mean([o for _, o in xs]),
                                                  steady=np.mean([o for dt, o in xs if dt >= 5.0] or [np.nan]),
                                                  first=first))
    res = {}
    print(f"{'runtime':16s} {'condition':10s} {'n':>3s} {'whole %':>8s} {'after 5 s %':>11s} {'first ok s':>10s}")
    for rt in rts:
        for c, v in sorted(acc[rt].items()):
            fi = [x["first"] for x in v if x["first"] is not None]
            r = dict(n=len(v), whole=float(np.mean([x["all"] for x in v])), steady=float(np.nanmean([x["steady"] for x in v])),
                     first_s=float(np.median(fi)) if fi else None, never=sum(x["first"] is None for x in v))
            res.setdefault(rt, {})[c] = r
            print(f"{rt:16s} {c:10s} {r['n']:3d} {r['whole'] * 100:8.1f} {r['steady'] * 100:11.1f} "
                  f"{(r['first_s'] if r['first_s'] is not None else float('nan')):10.2f}" + (f"  never {r['never']}" if r["never"] else ""))
    json.dump(res, open(os.path.join(os.path.dirname(__file__), "results", f"detect_{os.path.basename(tdir.rstrip('/'))}.json"), "w"), indent=1)
