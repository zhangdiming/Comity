import collections, glob, gzip, json, os
import numpy as np
from scipy.stats import wilcoxon
from analyze_r4 import phase_rows, boot_ci

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
T = os.path.dirname(R)
PERIODIC = (1, 3, 5, 6, 8)
DUTY = PERIODIC


def holm(ps):

    idx = [i for i, p in enumerate(ps) if p is not None]; order = sorted(idx, key=lambda i: ps[i]); out = list(ps); run = 0.0
    for j, i in enumerate(order):
        run = max(run, min(1.0, (len(order) - j) * ps[i])); out[i] = run
    return out


def test(rows, a, b, m, phases=None, sel=lambda r: True):
    key = lambda r: (r["model"], r["seed"], r["phase"])
    ok = lambda r: r.get(m) is not None and (phases is None or r["phase"] in phases) and sel(r)
    A = {key(r): r[m] for r in rows if r["rt"] == a and ok(r)}; B = {key(r): r[m] for r in rows if r["rt"] == b and ok(r)}
    ks = sorted(set(A) & set(B))
    if len(ks) < 6: return None
    d = np.array([A[k] - B[k] for k in ks])
    by_seed, by_run = collections.defaultdict(list), collections.defaultdict(list)
    for k, v in zip(ks, d): by_seed[k[1]].append(v); by_run[k[:2]].append(v)
    run = np.array([np.mean(v) for v in by_run.values()])
    return dict(n=len(ks), mean=float(d.mean()), p=float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0,
                ci_seeds=boot_ci([np.mean(v) for v in by_seed.values()]), n_runs=len(run),
                runs_lower=int((run < 0).sum()), p_run=float(wilcoxon(run).pvalue) if np.any(run != 0) else 1.0)


def trace_rows(tdir):
    cache = f"{R}/rows_{os.path.basename(tdir)}.json"
    if os.path.exists(cache): return json.load(open(cache))
    rows = [r for f in sorted(glob.glob(f"{tdir}/*.json.gz")) for r in phase_rows(f)[0]]
    json.dump(rows, open(cache, "w")); return rows


def families(rows, metric, phases, cotenants, models, secondary):
    out = dict(primary=test(rows, "edgeadart-typed", "edgeadart", metric, phases))
    for name, tests in (("per_cotenant", {c: (lambda r, c=c: r["cond"] == c) for c in cotenants}),
                        ("per_model", {m: (lambda r, m=m: r["model"] == m) for m in models})):
        res = {k: test(rows, "edgeadart-typed", "edgeadart", metric, phases, s) for k, s in tests.items()}
        adj = holm([v["p"] if v else None for v in res.values()])
        for (k, v), q in zip(res.items(), adj):
            if v: v["p_holm"] = q
        out[name] = res
    res = {f"{a}-vs-{b}:{m}" + (f"@{ph[0]}" if ph and len(ph) == 1 else ""): test(rows, a, b, m, ph) for a, b, m, ph in secondary}
    adj = holm([v["p"] if v else None for v in res.values()])
    for (k, v), q in zip(res.items(), adj):
        if v: v["p_holm"] = q
    out["secondary"] = res
    return out


def release_starts(tdir):

    out, rows = [], []
    for f in sorted(glob.glob(f"{tdir}/*.json.gz")):
        tr = json.load(gzip.open(f)); m = tr["args"]["model"]
        rt, seed = os.path.basename(f)[len(m) + 1:-8].rsplit("_s", 1)
        starts = [b for p, b in tr["bounds"] if p >= 0]; ends = starts[1:] + [tr["duration"]]
        for ph, v in tr["ct_lat"].items():
            P = tr["phases"][int(ph)]
            if not P.get("gpulat"): continue
            period = 1.0 / float(P["gpulat"].split(":")[1]); lat = np.array([np.nan if x is None else x for x in v["lat_ms"]])
            L = ends[int(ph)] - starts[int(ph)]; d0 = L - (len(lat) - 0.5) * period
            rel = d0 + np.arange(len(lat)) * period; cond = P.get("lat") or "lat_gpu"
            a = tr["alone"][cond]["ct_p99"]
            out.append(dict(rt=rt, model=m, seed=int(seed), phase=int(ph), cond=cond, start_s=float(d0)))
            x_old = lat[np.arange(len(lat)) * period >= 5.0]; x_new = lat[rel >= 5.0]
            if np.isfinite(x_new).any():
                rows.append(dict(model=m, rt=rt, seed=int(seed), phase=int(ph), cond=cond,
                                 ct_p99_old=float(np.nanpercentile(x_old, 99)) / a, ct_p99=float(np.nanpercentile(x_new, 99)) / a))
    return out, rows


def seed_mean(rows, rt, m):
    per = collections.defaultdict(list)
    for r in rows:
        if r["rt"] == rt and r.get(m) is not None: per[r["seed"]].append(r[m])
    xs = [np.mean(v) for v in per.values()]
    return dict(mean=float(np.mean(xs)), ci=boot_ci(xs)) if xs else None


def mem3():
    out = {}
    for f in sorted(glob.glob(f"{R}/charac_*.jsonl")):
        m = os.path.basename(f)[7:-6]
        if m.startswith(("pm", "smoke")): continue
        rows = [json.loads(l) for l in open(f)]; c = collections.defaultdict(dict)
        for r in rows: c[(r["cond"], r["rate"])][r["cfg"]] = r
        dm, same = [], 0; n = 0
        for (cond, rate), cell in c.items():
            if cond != "mem3" or ("nominal", rate) not in c: continue
            nom = c[("nominal", rate)]; ks = [k for k in cell if k in nom]
            dm += [cell[k]["miss"] - nom[k]["miss"] for k in ks]
            best = lambda cc: min(ks, key=lambda k: (round(cc[k]["miss"], 3), cc[k]["p95"] or 1e9))
            n += 1; same += best(cell) == best(nom)

            out.setdefault(m, {}).setdefault("best_nominal_under_mem3", []).append(
                (rate, round(nom[best(nom)]["miss"], 4), round(cell[best(nom)]["miss"], 4), round(cell[best(cell)]["miss"], 4)))
        dm = np.array(dm)
        out[m].update(n_cfg=len(dm), mean_diff=float(dm.mean()), median_abs=float(np.median(np.abs(dm))),
                      share_within_1pt=float(np.mean(np.abs(dm) <= 0.01)), same_best=f"{same}/{n}",
                      mem_avail_min=min(r["mem_avail_mb"] for r in rows if r["cond"] == "mem3" and r.get("mem_avail_mb")))
    return out


if __name__ == "__main__":
    models = ("deit_tiny", "efficientnet_lite0", "mobilenetv3_small", "yolo11n", "yolo11n_seg", "yolov8n")
    res = {}
    held = json.load(open(f"{R}/heldout_summary_traces_heldout.json"))["rows"]
    res["heldout"] = families(held, "ct_p99", PERIODIC, ("lat_h1", "lat_h2"), models,
                              [("edgeadart-typed", "edgeadart", "miss", None), ("edgeadart-typed", "async-best", "miss", None),
                               ("edgeadart-typed", "gradient2", "miss", None), ("edgeadart-typed", "edgeadart", "ct_miss", PERIODIC),
                               ("edgeadart-typed-pf", "edgeadart-typed", "ct_p99", PERIODIC),
                               ("edgeadart-typed", "edgeadart", "ct_thr", (2, 7))])
    heavy = trace_rows(f"{T}/traces_heavy")
    for r in heavy: r["cond"] = r["cond"]
    res["heavy"] = families(heavy, "ct_p99", PERIODIC, ("lat_h3", "lat_h4"), models,
                            [("known-kind", "edgeadart-typed", "ct_p99", PERIODIC), ("known-kind", "oracle-polite", "ct_p99", PERIODIC),
                             ("known-kind", "edgeadart-typed", "miss", None), ("edgeadart-typed", "edgeadart", "miss", None),
                             ("edgeadart-typed", "async-best", "miss", None), ("edgeadart-typed", "oracle-polite", "miss", None)])
    main = json.load(open(f"{R}/r4_summary_traces_r4.json"))["rows"]
    sec = {f"edgeadart-vs-{b}:miss": test(main, "edgeadart", b, "miss") for b in ("gradient2", "edgeadart-greedy", "async-nom", "async-best")}
    sec["edgeadart-vs-oracle-polite:ct_p99"] = test(main, "edgeadart", "oracle-polite", "ct_p99")
    for (k, v), q in zip(sec.items(), holm([v["p"] for v in sec.values()])): v["p_holm"] = q
    res["main"] = sec

    res["oracle_greedy"] = {m: dict(greedy=seed_mean(main, "oracle-greedy", m), polite=seed_mean(main, "oracle-polite", m),
                                    test=test(main, "oracle-greedy", "oracle-polite", m))
                            for m in ("ct_p99", "ct_p99_ms", "ct_thr", "miss")}
    res["oracle_greedy"]["ct_p99_lat_gpu"] = test(main, "oracle-greedy", "oracle-polite", "ct_p99", None, lambda r: r["cond"] == "lat_gpu")
    res["oracle_greedy"]["ct_thr_gpu1"] = test(main, "oracle-greedy", "oracle-polite", "ct_thr", None, lambda r: r["cond"] == "gpu1")

    res["release"] = {}
    for name in ("traces_heldout", "traces_heavy", "traces_r4"):
        st, rows = release_starts(f"{T}/{name}"); by = collections.defaultdict(list)
        for s in st: by[s["cond"]].append(s["start_s"])
        r7 = dict(start_s={c: dict(median=float(np.median(v)), min=float(np.min(v)), max=float(np.max(v)), n=len(v))
                           for c, v in by.items()})
        rts = sorted({r["rt"] for r in rows})
        r7["after5"] = {rt: dict(old=seed_mean(rows, rt, "ct_p99_old"), new=seed_mean(rows, rt, "ct_p99")) for rt in rts}
        if "edgeadart-typed" in rts:
            r7["tests"] = {f"edgeadart-typed-vs-{b}": dict(old=test([dict(r, x=r["ct_p99_old"]) for r in rows], "edgeadart-typed", b, "x"),
                                                         new=test(rows, "edgeadart-typed", b, "ct_p99"))
                           for b in ("edgeadart", "oracle-polite", "known-kind") if b in rts}
        res["release"][name] = r7
    res["mem3"] = mem3()


    cache = f"{R}/rows_traces_duty.json"
    if not os.path.exists(cache):
        from analyze_duty import rows_of
        json.dump(rows_of(sorted(glob.glob(f"{T}/traces_duty/*.json.gz"))), open(cache, "w"))
    duty = json.load(open(cache))
    res["duty"] = families(duty, "ct_thr", DUTY, ("be_lo", "be_hi"), models,
                           [("edgeadart-typed", "edgeadart", "ct_thr", (ph,)) for ph in DUTY] +
                           [("edgeadart-typed", "edgeadart", "ct_thr5", DUTY)] +
                           [(a, b, m, DUTY if m != "miss" else None) for a, b in (("known-kind", "edgeadart-typed"),
                            ("known-kind", "oracle-polite"), ("known-kind", "edgeadart"), ("known-kind", "async-best"))
                            for m in ("ct_thr", "miss")] +
                           [("edgeadart-typed", b, "miss", None) for b in ("edgeadart", "async-best", "oracle-polite")])
    json.dump(res, open(f"{R}/stats_review.json", "w"), indent=1)
    with open(f"{R}/stats_review.txt", "w") as fh:
        def w(*a):
            s = " ".join(map(str, a)); print(s); fh.write(s + "\n")
        t = lambda v: (f"n {v['n']} mean {v['mean']:+.4f} p {v['p']:.2g}" + (f" holm {v['p_holm']:.2g}" if "p_holm" in v else "") +
                       f" | runs {v['runs_lower']}/{v['n_runs']} lower, p_run {v['p_run']:.2g} | seed CI {v['ci_seeds'][0]:+.4f} {v['ci_seeds'][1]:+.4f}") if v else "-"
        for ev in ("heldout", "heavy", "duty"):
            w(f"== {ev}"); w("  primary:", t(res[ev]["primary"]))
            for fam in ("per_cotenant", "per_model", "secondary"):
                for k, v in res[ev][fam].items(): w(f"  {fam} {k}: {t(v)}")
        w("== main"); [w(f"  {k}: {t(v)}") for k, v in res["main"].items()]
        w("== C009 oracle-greedy vs oracle-polite (main timeline)")
        for k, v in res["oracle_greedy"].items():
            if "greedy" in v: w(f"  {k}: greedy {v['greedy']} polite {v['polite']} | {t(v['test'])}")
            else: w(f"  {k}: {t(v)}")
        w("== C007 release start and after-5-s p99/alone (old = releases assumed from the phase start)")
        for name, r7 in res["release"].items():
            w(f"  {name} start_s {r7['start_s']}")
            for rt, v in r7["after5"].items():
                w(f"    {rt:18s} old {v['old']['mean']:.3f} new {v['new']['mean']:.3f} {v['new']['ci']}")
            for k, v in r7.get("tests", {}).items(): w(f"    {k} old: {t(v['old'])}\n    {k} new: {t(v['new'])}")
        w("== C010 mem3 vs nominal (first characterisation)")
        for m, v in res["mem3"].items(): w(f"  {m}: {v}")
