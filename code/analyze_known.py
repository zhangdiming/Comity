import collections, glob, gzip, json, os, sys
import numpy as np
from analyze_heldout import PERIODIC, R, TDIR, cells_of, mean_ci, offline, paired, steady_rows, timeline_h
from analyze_r4 import boot_ci, phase_rows

RTS = ("oracle-polite", "edgeadart-typed", "edgeadart-typed-pf", "edgeadart", "async-best")
BINS = ((0, 1), (1, 2), (2, 3), (3, 5), (5, 99))


def ran(files):

    out = {}
    for f in files:
        tr = json.load(gzip.open(f)); m = tr["args"]["model"]
        rt, seed = os.path.basename(f)[len(m) + 1:-8].rsplit("_s", 1)
        for ph in PERIODIC:
            ks = [c[2] for c in tr["ctl"] if c[1] == ph]
            if ks: out[(m, rt, int(seed), ph)] = ks[-1]
    return out


def since_switch(files, rts):

    pool = collections.defaultdict(lambda: collections.defaultdict(list))
    for f in files:
        tr = json.load(gzip.open(f)); m = tr["args"]["model"]
        if os.path.basename(f)[len(m) + 1:-8].rsplit("_s", 1)[0] not in rts: continue
        ts = np.array([c[0] for c in tr["ctl"]]); ks = [c[2] for c in tr["ctl"]]
        sw = np.array([ts[0]] + [ts[i] for i in range(1, len(ks)) if ks[i] != ks[i - 1]])
        t0 = dict(tr["bounds"])
        for ph, v in tr["ct_lat"].items():
            ph = int(ph); P = tr["phases"][ph]; hz = float(P["gpulat"].split(":")[1])
            x = np.array([np.nan if y is None else y for y in v["lat_ms"]]); t = t0[ph] + np.arange(len(x)) / hz
            j = np.searchsorted(ts, t, side="right") - 1; k = np.searchsorted(sw, t, side="right") - 1
            dt = t - np.maximum(np.where(k >= 0, sw[np.maximum(k, 0)], -1e9), t0[ph])
            b = np.searchsorted([hi for _, hi in BINS], dt, side="right")
            for i in np.flatnonzero((j >= 0) & np.isfinite(x)): pool[(m, ph, ks[j[i]])][b[i]].append(x[i])
    out = {}
    for b, (lo, hi) in enumerate(BINS[:-1]):
        r = [np.percentile(d[b], 99) / np.percentile(d[len(BINS) - 1], 99) for d in pool.values()
             if len(d[b]) >= 100 and len(d[len(BINS) - 1]) >= 300]
        out[f"{lo}-{hi}s"] = dict(n=len(r), median=float(np.median(r)), mean=float(np.mean(r))) if r else None
    return out


def known(rows, cfgs, steady=False):

    meas = {(r["model"], r["rt"], r["seed"], r["phase"]): r for r in rows if r.get("ct_p99") is not None}
    out, val = [], []
    for m in sorted({r["model"] for r in rows}):
        _, held, alone = cells_of(m)
        for o in offline(m, timeline_h()):
            ph, cell, a = o["phase"], held[(o["cond"], o["load"])], alone[o["cond"]]["ct_p99"]
            cv = lambda k: cell[k]["ct_p99"] / a if k in cell and cell[k].get("ct_p99") else None
            xk = o["typed_periodic"]["cfg"]
            for seed in sorted({k[2] for k in meas if k[0] == m and k[3] == ph}):
                orc, asy = meas.get((m, "oracle-polite", seed, ph)), meas.get((m, "async-best", seed, ph))
                xo, xa = cfgs.get((m, "oracle-polite", seed, ph)), cfgs.get((m, "async-best", seed, ph))
                if orc is None: continue
                scale = orc["ct_p99"] / cv(xo)
                src = "oracle" if xk == xo else "async-best" if asy and xk == xa else None
                v = orc["ct_p99"] if src == "oracle" else asy["ct_p99"] if src else cv(xk)
                out.append(dict(model=m, rt="known-kind", seed=seed, phase=ph, cond=o["cond"], cfg=xk, src=src or "estimated",
                                ct_p99=v, ct_p99_scaled=v if src else cv(xk) * scale, alone_ms=a,
                                **{k: None if steady else (orc[k] if src == "oracle" else asy[k] if src else None)
                                   for k in ("miss", "ct_miss")}))
                if asy and xa != xo and cv(xa):
                    val.append(dict(model=m, seed=seed, phase=ph, measured=asy["ct_p99"], cell=cv(xa), scaled=cv(xa) * scale))
    return out, val


def summary(rows, kk, val):
    alone = {(r["model"], r["cond"]): r["alone_ms"] for r in kk}
    allr = [dict(r, ct_p99_ms=r["ct_p99"] * alone[(r["model"], r["cond"])]) for r in rows + kk if r["phase"] in PERIODIC]
    direct = {(r["model"], r["seed"], r["phase"]) for r in kk if r["src"] != "estimated"}
    sub = [r for r in allr if (r["model"], r["seed"], r["phase"]) in direct]
    lat = lambda c: (lambda r: r["cond"] == c)
    def err(key):

        d = collections.defaultdict(list)
        for v in val: d[v["seed"]].append(v[key] - v["measured"])
        e = np.concatenate(list(d.values()))
        return dict(mean=float(e.mean()), ci_seeds=boot_ci([np.mean(x) for x in d.values()]), mean_abs=float(np.abs(e).mean()))
    res = dict(n=len(kk), n_measured=len(direct), sources=dict(collections.Counter(r["src"] for r in kk)),
               means={rt: mean_ci(allr, rt, "ct_p99", PERIODIC) for rt in ("known-kind",) + RTS},
               means_measured_only={rt: mean_ci(sub, rt, "ct_p99", PERIODIC) for rt in ("known-kind",) + RTS},
               per_cotenant={c_: {rt: mean_ci(allr, rt, "ct_p99", PERIODIC, lat(c_)) for rt in ("known-kind",) + RTS}
                             for c_ in ("lat_h1", "lat_h2")},
               tests={f"{a}-vs-{b}": paired(allr, a, b, "ct_p99", PERIODIC) for a, b in
                      (("edgeadart-typed", "known-kind"), ("known-kind", "edgeadart"), ("known-kind", "oracle-polite"),
                       ("known-kind", "async-best"), ("edgeadart-typed-pf", "known-kind"))},
               tests_measured_only={f"{a}-vs-{b}": paired(sub, a, b, "ct_p99", PERIODIC) for a, b in
                                    (("edgeadart-typed", "known-kind"), ("known-kind", "edgeadart"))},
               tests_ms={f"{a}-vs-{b}": paired(allr, a, b, "ct_p99_ms", PERIODIC) for a, b in
                         (("edgeadart-typed", "known-kind"), ("known-kind", "edgeadart"), ("known-kind", "async-best"))},
               ct_miss_measured_only={rt: mean_ci(sub, rt, "ct_miss", PERIODIC) for rt in ("known-kind",) + RTS},
               validation=dict(n=len(val), cell=err("cell"), scaled=err("scaled")) if val else None)
    mu = {rt: res["means"][rt]["mean"] for rt in res["means"]}
    gap = mu["edgeadart"] - mu["oracle-polite"]
    res["gap_closed"] = {rt: (mu["edgeadart"] - mu[rt]) / gap for rt in ("known-kind", "edgeadart-typed", "edgeadart-typed-pf")}
    res["detection_share"] = (mu["edgeadart"] - mu["edgeadart-typed"]) / (mu["edgeadart"] - mu["known-kind"])
    return res


if __name__ == "__main__":
    files = sorted(glob.glob(f"{TDIR}/*.json.gz"))
    rows = [r for f in files for r in phase_rows(f)[0] if r["rt"] in RTS]
    cfgs = ran(files)
    res = dict(since_switch=dict(all_runtimes=since_switch(files, RTS + ("gradient2",)),
                                 oracle_async=since_switch(files, ("oracle-polite", "async-best"))))
    kk, val = known(rows, cfgs)
    res["whole"] = summary(rows, kk, val)
    miss = [r for r in kk if r["miss"] is not None]
    res["whole"]["own_miss_measured_only"] = {
        rt: float(np.mean([x["miss"] for x in rows if x["rt"] == rt and (x["model"], x["seed"], x["phase"]) in
                           {(r["model"], r["seed"], r["phase"]) for r in miss}])) for rt in RTS}
    res["whole"]["own_miss_measured_only"]["known-kind"] = float(np.mean([r["miss"] for r in miss]))
    st = [r for r in steady_rows(files) if r["rt"] in RTS]
    kk5, val5 = known(st, cfgs, steady=True)
    res["steady5"] = summary(st, kk5, val5)
    res["rows"] = kk; res["validation_rows"] = val
    json.dump(res, open(f"{R}/known_kind.json", "w"), indent=1)

    lines = []
    p = lambda s="": lines.append(s)
    p("co-tenant p99 by time since the last switch or phase start, relative to >= 5 s (per model, phase, configuration)")
    for k, v in res["since_switch"].items():
        p(f"  {k:13s} " + "  ".join(f"{b}: n={d['n']} median {d['median']:.3f} mean {d['mean']:.3f}" for b, d in v.items() if d))
    for name in ("whole", "steady5"):
        s = res[name]
        p(f"\n[{name}] known-kind units {s['n']} ({s['sources']}); measured {s['n_measured']}")
        v = s["validation"]
        p(f"  validation on async-best (n={v['n']}): " + "; ".join(
            f"{k} error mean {v[k]['mean']:+.3f} [{v[k]['ci_seeds'][0]:+.3f},{v[k]['ci_seeds'][1]:+.3f}] |.| {v[k]['mean_abs']:.3f}"
            for k in ("cell", "scaled")))
        sc = [r["ct_p99_scaled"] for r in (res["rows"] if name == "whole" else kk5)]
        p(f"  known-kind mean with the scaled estimator: {np.mean(sc):.3f}")
        p(f"  {'runtime':19s} {'all units':>24s} {'measured units':>24s} {'lat_h1':>7s} {'lat_h2':>7s}")
        for rt in ("known-kind",) + RTS:
            a, b = s["means"][rt], s["means_measured_only"][rt]
            p(f"  {rt:19s} {a['mean']:7.3f} [{a['ci'][0]:.3f},{a['ci'][1]:.3f}] {b['mean']:7.3f} [{b['ci'][0]:.3f},{b['ci'][1]:.3f}]"
              f" {s['per_cotenant']['lat_h1'][rt]['mean']:7.3f} {s['per_cotenant']['lat_h2'][rt]['mean']:7.3f}")
        p("  gap to the oracle closed (from edgeadart): " + ", ".join(f"{k} {v:.0%}" for k, v in s["gap_closed"].items())
          + f"; detection share of the known-kind gain {s['detection_share']:.0%}")
        for grp in ("tests", "tests_measured_only", "tests_ms"):
            for k, t in s[grp].items():
                p(f"  {grp[6:] or 'all':13s} {k:36s} n={t['n']:3d} mean {t['mean_diff']:+.4f} seed CI [{t['ci_seeds'][0]:+.4f},"
                  f"{t['ci_seeds'][1]:+.4f}] lower/higher {t['lower']}/{t['higher']} p={t['p']:.2g}")
    cm = res["whole"]["ct_miss_measured_only"]
    p("co-tenant deadline miss in the measured known-kind units: " + ", ".join(f"{k} {v['mean'] * 100:.3f}%" for k, v in cm.items() if v))
    om = res["whole"]["own_miss_measured_only"]
    p("\nown SLO miss in the measured known-kind units: " + ", ".join(f"{k} {v * 100:.2f}%" for k, v in om.items()))
    p("\nper phase (whole): model phase cond cfg source | mean known-kind / typed / edgeadart / oracle")
    for m in sorted({r["model"] for r in kk}):
        for ph in PERIODIC:
            ks = [r for r in kk if r["model"] == m and r["phase"] == ph]
            mu = lambda rt: np.mean([r["ct_p99"] for r in rows if r["rt"] == rt and r["model"] == m and r["phase"] == ph])
            p(f"  {m:18s} {ph} {ks[0]['cond']} {ks[0]['cfg']:11s} {ks[0]['src']:10s} | {np.mean([r['ct_p99'] for r in ks]):.3f}"
              f" / {mu('edgeadart-typed'):.3f} / {mu('edgeadart'):.3f} / {mu('oracle-polite'):.3f}")
    open(f"{R}/known_kind.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
