import collections, glob, gzip, json, os, sys
import numpy as np
from scipy.stats import wilcoxon

R = os.path.join(os.path.dirname(__file__), "results")
TDIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "traces_r4")
BASE = sys.argv[2] if len(sys.argv) > 2 else "edgeadart"
ALONE_LAT = {}


def alone_lat(model, kind):
    if (model, kind) not in ALONE_LAT:
        f = f"{R}/charac3_{model}.jsonl"; v = None
        if os.path.exists(f):
            for l in open(f):
                r = json.loads(l)
                if r["cfg"] == "alone" and r["cond"] == f"lat_{kind}": v = r["ct_p99"]
        ALONE_LAT[(model, kind)] = v
    return ALONE_LAT[(model, kind)]


def phase_rows(path):
    tr = json.load(gzip.open(path))
    model, rt, seed = tr["args"]["model"], *os.path.basename(path)[:-8].rsplit("_s", 1)
    rt = rt[len(model) + 1:]; seed = int(seed)
    starts = [b for p, b in tr["bounds"] if p >= 0]; ends = starts[1:] + [tr["duration"]]
    alone = tr.get("alone", {}); ct_lat = {int(k): v for k, v in tr.get("ct_lat", {}).items()}
    by = collections.defaultdict(list)
    for r in tr["records"]: by[r["phase"]].append(r)
    out = []
    for ph, (t0, t1) in enumerate(zip(starts, ends)):
        P = tr["phases"][ph]; rs = by[ph]
        tel = [s for s in tr["telemetry"] if t0 + 1.0 <= s["t"] < t1]
        ok = [r["lat"] for r in rs if not r["dropped"]]
        row = dict(model=model, rt=rt, seed=seed, phase=ph, rate=P["rate"],
                   cond=(P.get("lat") or "lat_gpu") if P.get("gpulat") else "lat_cpu" if P.get("cpulat") else
                   "".join(f"{k}{P[k]}" for k in ("cpu", "gpu", "mem") if P.get(k)) or "nominal",
                   miss=float(np.mean([r["dropped"] or r["lat"] > tr["slo"] for r in rs])) if rs else None,
                   p95=float(np.percentile(ok, 95) * 1e3) if ok else None,
                   workers=float(np.mean([int(r["cfg"].split("-")[1][1:]) for r in rs if r["cfg"].count("-") == 2])) if rs else None,
                   power=float(np.mean([s["power_w"] for s in tel])) if tel else None)
        rel = []
        for kind in ("cpu", "gpu"):
            a = alone.get(row["cond"], {}).get(f"ct_{kind}_rate")
            xs = [s[f"ct_{kind}_rate"] for s in tel if s.get(f"ct_{kind}_rate") is not None]
            if P.get(kind) and a and xs: rel.append(np.mean(xs) / a)
        row["ct_thr"] = float(np.mean(rel)) if rel else None
        if ph in ct_lat:
            kind = ct_lat[ph]["kind"]; lat = np.array([np.nan if x is None else x for x in ct_lat[ph]["lat_ms"]])
            period = 1e3 / float((P.get("gpulat") or "x:1").split(":")[1] if kind == "gpu" else (P.get("cpulat") or "1:x").split(":")[0])
            if np.isfinite(lat).any():
                p99 = float(np.nanpercentile(lat, 99)); a = alone.get(row["cond"], {}).get("ct_p99") or alone_lat(model, kind)
                row.update(ct_p99_ms=p99, ct_p99=p99 / a if a else None,
                           ct_miss=float(np.mean(np.isnan(lat) | (np.nan_to_num(lat, nan=1e9) > period))))
        if row["cond"] == "nominal" and tel and ok:
            row["mj_req"] = row["power"] * (t1 - t0) / len(ok) * 1e3
        out.append(row)
    return out, tr["switches"]


def boot_ci(x, n=2000, rng=np.random.default_rng(0)):
    x = np.asarray(x, float)
    if len(x) < 2: return [float(x.mean()), float(x.mean())] if len(x) else [None, None]
    m = rng.choice(x, (n, len(x))).mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


if __name__ == "__main__":
    rows, sw = [], collections.defaultdict(list)
    for f in sorted(glob.glob(f"{TDIR}/*.json.gz")):
        r, s = phase_rows(f); rows += r; sw[r[0]["rt"]].append(s)
    rts = sorted({r["rt"] for r in rows}); metrics = ("miss", "ct_thr", "ct_p99", "ct_miss", "mj_req", "workers", "power")
    summ = {}
    for rt in rts:
        rs = [r for r in rows if r["rt"] == rt]; summ[rt] = dict(switches=float(np.mean(sw[rt])), n_runs=len(sw[rt]))
        for m in metrics:
            per_seed = collections.defaultdict(list)
            for r in rs:
                if r.get(m) is not None: per_seed[r["seed"]].append(r[m])
            xs = [np.mean(v) for v in per_seed.values()]
            if xs: summ[rt][m] = dict(mean=float(np.mean(xs)), ci=boot_ci(xs))
    tests = {}
    key = lambda r: (r["model"], r["seed"], r["phase"])
    base = {key(r): r for r in rows if r["rt"] == BASE}
    for rt in rts:
        if rt == BASE or not base: continue
        other = {key(r): r for r in rows if r["rt"] == rt}
        for m in metrics:
            pairs = [(base[k][m], other[k][m]) for k in base if k in other and base[k].get(m) is not None and other[k].get(m) is not None]
            if len(pairs) >= 6:
                a = np.array(pairs); d = a[:, 0] - a[:, 1]
                p = wilcoxon(a[:, 0], a[:, 1]).pvalue if np.any(d != 0) else 1.0
                tests[f"{BASE}-vs-{rt}:{m}"] = dict(n=len(a), mean_diff=float(d.mean()), p=float(p))
    print(f"{'runtime':17s} {'own miss %':>16s} {'co-tenant thr':>16s} {'co-tenant p99 x':>16s} {'ct dl-miss %':>12s} {'mJ/req':>8s} {'workers':>7s} {'sw':>5s}")
    f = lambda d, m, s=1: (f"{d[m]['mean'] * s:6.2f} [{d[m]['ci'][0] * s:5.2f},{d[m]['ci'][1] * s:5.2f}]" if m in d else "-")
    for rt in rts:
        d = summ[rt]
        print(f"{rt:17s} {f(d, 'miss', 100):>16s} {f(d, 'ct_thr'):>16s} {f(d, 'ct_p99'):>16s} "
              f"{(d['ct_miss']['mean'] * 100 if 'ct_miss' in d else float('nan')):12.2f} {(d['mj_req']['mean'] if 'mj_req' in d else float('nan')):8.1f} "
              f"{(d['workers']['mean'] if 'workers' in d else float('nan')):7.2f} {d['switches']:5.0f}")
    for k, v in tests.items():
        if v["p"] < 0.05: print(f"  {k}: diff {v['mean_diff']:+.4f} (n={v['n']}, p={v['p']:.1e})")
    json.dump(dict(summary=summ, tests=tests, rows=rows), open(f"{R}/r4_summary{'_' + os.path.basename(TDIR.rstrip('/')) if len(sys.argv) > 1 else ''}.json", "w"), indent=1)
