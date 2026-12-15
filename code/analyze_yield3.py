import bisect, collections, glob, gzip, json, os, sys
import numpy as np
from scipy.stats import wilcoxon
from analyze_r4 import phase_rows
from analyze_heldout import paired, steady_rows

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
PERIODIC, BEST_EFFORT = (1, 3, 5, 6, 8), (2, 7)
RTS = ("announced-yield", "announced2", "announced2-yield")
TASK = dict(yolo11n="det", yolov8n="det", yolo11n_seg="seg", mobilenetv3_small="cls", efficientnet_lite0="cls", deit_tiny="cls")
HELDOUT = ("yolo11n_seg", "deit_tiny")


def name(f, tr):
    m = tr["args"]["model"]; rt, seed = os.path.basename(f)[len(m) + 1:-8].rsplit("_s", 1)
    return m, rt, int(seed)


def timing(tr):

    b = dict(tr["bounds"]); ctl = tr["ctl"]; tc = [c[0] for c in ctl]
    phs = sorted(int(k) for k in tr["ct_lat"]); out = {}
    if not phs: return out
    t_abs0 = tr["ct_rel"][0]["t0"] - b[phs[0]]
    for ph, cr in zip(phs, tr["ct_rel"]):
        t0 = b[ph]; t1 = b.get(ph + 1, tr["duration"]); rel = [t0 + x for x in cr["rel"]]
        cfg_at = lambda t: ctl[bisect.bisect_right(tc, t) - 1][2] if bisect.bisect_right(tc, t) > 0 else ""
        on = [cfg_at(t).endswith("-y") for t in rel]
        first_y = next((c[0] for c in ctl if c[1] == ph and rel and c[0] >= rel[0] - 0.25 and c[2].endswith("-y")), None)
        ev = [(round(e[0] - t_abs0 - t0, 2), *e[1:]) for e in tr["ctl_events"] if t0 <= e[0] - t_abs0 < t1]
        out[ph] = dict(coverage=float(np.mean(on)) if on else None, n_jobs=len(rel),
                       first_job=round(rel[0] - t0, 3) if rel else None,
                       delay=round(max(first_y - rel[0], 0.0), 3) if first_y is not None and rel else None,
                       fallbacks=sum(1 for e in ev if e[1] == "fallback"), events=ev)
    return out


def platform(tr):
    tel = tr["telemetry"]; g = lambda k: [s[k] for s in tel if s.get(k) is not None]
    return dict(power=float(np.mean(g("power_w"))), power_max=float(max(g("power_w"))), tj_max=float(max(g("temp_c"))),
                throttle=int(max(g("throttle") or [0])), clk_cap=int(max(g("clk_cap") or [0])),
                gpu_mhz_min=float(min(g("gpu_mhz"))), mem_used_max=float(max(g("mem_used_mb"))),
                rss_max=float(max(g("rss_mb"))), tj_start=tr.get("tj_start"), cooldown_s=tr.get("cooldown_s"),
                miss=float(np.mean([r["dropped"] or r["lat"] > tr["slo"] for r in tr["records"]])))


def paired_runs(runs, a, b, k):
    A = {(r["model"], r["seed"]): r[k] for r in runs if r["rt"] == a}; B = {(r["model"], r["seed"]): r[k] for r in runs if r["rt"] == b}
    ks = sorted(set(A) & set(B)); x, y = np.array([A[q] for q in ks], float), np.array([B[q] for q in ks], float); d = x - y
    return dict(n=len(ks), mean_a=float(x.mean()), mean_b=float(y.mean()), lower=int((d < 0).sum()), higher=int((d > 0).sum()),
                p=float(wilcoxon(x, y).pvalue) if np.any(d != 0) else 1.0) if len(ks) >= 6 else None


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0.0] * len(ps); run = 0.0
    for j, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - j) * ps[i])); adj[i] = run
    return adj


if __name__ == "__main__":
    dev = "--dev" in sys.argv; argv = [x for x in sys.argv[1:] if x != "--dev"]
    tdir = argv[0] if argv else os.path.join(os.path.dirname(os.path.abspath(__file__)), "traces_y3dev" if dev else "traces_yield3")
    files = sorted(glob.glob(f"{tdir}/*.json.gz")); rows, runs, cov = [], [], []
    for f in files:
        rows += phase_rows(f)[0]
        tr = json.load(gzip.open(f)); m, rt, seed = name(f, tr)
        runs.append(dict(model=m, rt=rt, seed=seed, fallbacks=sum(1 for e in tr["ctl_events"] if len(e) > 1 and e[1] == "fallback"),
                         **platform(tr)))
        for ph, d in timing(tr).items():
            cov.append(dict(model=m, rt=rt, seed=seed, phase=ph, cond=tr["phases"][ph].get("lat"), **{k: v for k, v in d.items() if k != "events"}))
    rts = [rt for rt in RTS if any(r["rt"] == rt for r in runs)]
    S = dict(n_traces=len(files))
    if dev:
        for r in rows: r["ct_p99"] = r.get("ct_p99_ms")
    steady = [] if dev else steady_rows(files)
    lvl = lambda rs, rt, ph=PERIODIC, sel=lambda r: True: float(np.mean([r["ct_p99"] for r in rs if r["rt"] == rt and r["phase"] in ph
                                                                         and r.get("ct_p99") is not None and sel(r)] or [np.nan]))
    S["levels"] = {rt: dict(ct_p99=lvl(rows, rt), ct_p99_steady=lvl(steady, rt) if steady else None,
                            coverage=float(np.mean([c["coverage"] for c in cov if c["rt"] == rt and c["coverage"] is not None])),
                            delay_median=float(np.median([c["delay"] for c in cov if c["rt"] == rt and c["delay"] is not None] or [np.nan])),
                            never_yielded=sum(1 for c in cov if c["rt"] == rt and c["delay"] is None),
                            fallbacks_per_run=float(np.mean([r["fallbacks"] for r in runs if r["rt"] == rt])),
                            miss=float(np.mean([r["miss"] for r in runs if r["rt"] == rt])),
                            miss_max=float(max(r["miss"] for r in runs if r["rt"] == rt)))
                   for rt in rts}
    S["per_phase"] = {rt: {ph: dict(ct_p99=lvl(rows, rt, (ph,)),
                                    coverage=float(np.mean([c["coverage"] for c in cov if c["rt"] == rt and c["phase"] == ph and c["coverage"] is not None] or [np.nan])),
                                    delay=float(np.median([c["delay"] for c in cov if c["rt"] == rt and c["phase"] == ph and c["delay"] is not None] or [np.nan])),
                                    fallbacks=int(sum(c["fallbacks"] for c in cov if c["rt"] == rt and c["phase"] == ph)))
                           for ph in PERIODIC} for rt in rts}
    S["per_model"] = {m: {rt: dict(ct_p99=lvl(rows, rt, sel=lambda r, m=m: r["model"] == m),
                                   miss=float(np.mean([r["miss"] for r in runs if r["rt"] == rt and r["model"] == m] or [np.nan])),
                                   fallbacks=float(np.mean([r["fallbacks"] for r in runs if r["rt"] == rt and r["model"] == m] or [np.nan])))
                          for rt in rts} for m in sorted({r["model"] for r in runs})}
    if not dev:
        h1 = paired(rows, "announced2-yield", "announced-yield", "ct_p99", PERIODIC)
        h2 = paired(rows, "announced2-yield", "announced2", "ct_p99", PERIODIC)
        adj = holm([h1["p"], h2["p"]]); h1["p_holm"], h2["p_holm"] = adj
        S["primary"] = dict(H1_new_vs_old_yield=h1, H2_yield_vs_noyield=h2)
        S["secondary"] = {
            "steady_new_vs_old_yield": paired(steady, "announced2-yield", "announced-yield", "ct_p99", PERIODIC),
            "steady_yield_vs_noyield": paired(steady, "announced2-yield", "announced2", "ct_p99", PERIODIC),
            "coverage_new_vs_old_yield": paired(cov, "announced2-yield", "announced-yield", "coverage", PERIODIC),
            **{f"miss_{lab}_{b}": paired(rows, "announced2-yield", b, "miss", ph)
               for lab, ph in (("all", None), ("periodic", PERIODIC)) for b in ("announced2", "announced-yield")},
            "fallbacks_new_vs_old_yield": paired_runs(runs, "announced2-yield", "announced-yield", "fallbacks"),
            "run_miss_new_yield_vs_noyield": paired_runs(runs, "announced2-yield", "announced2", "miss")}
        S["criterion_met"] = S["levels"]["announced2-yield"]["miss"] - S["levels"]["announced2"]["miss"] <= 0.01
        sel = dict(per_cotenant=lambda v: (lambda r: r["cond"] == v), per_task=lambda v: (lambda r: TASK[r["model"]] == v))
        for lab, rs in (("whole", rows), ("steady", steady)):
            for a, b in (("announced2-yield", "announced-yield"), ("announced2-yield", "announced2")):
                k = f"{a}_vs_{b}_{lab}"
                S.setdefault("per_cotenant", {})[k] = {ct: paired(rs, a, b, "ct_p99", PERIODIC, lambda r, ct=ct: r["cond"] == ct)
                                                       for ct in ("lat_h1", "lat_h2", "lat_h3", "lat_h4")}
                S.setdefault("per_task", {})[k] = {t: paired(rs, a, b, "ct_p99", PERIODIC, lambda r, t=t: TASK[r["model"]] == t)
                                                   for t in ("det", "seg", "cls")}
                S.setdefault("heldout", {})[k] = paired(rs, a, b, "ct_p99", PERIODIC, lambda r: r["model"] in HELDOUT)
                S.setdefault("dev_models", {})[k] = paired(rs, a, b, "ct_p99", PERIODIC, lambda r: r["model"] not in HELDOUT)
        agg = lambda rt, q, ph: [r[q] for r in rows if r["rt"] == rt and r["phase"] in ph and r.get(q) is not None]
        S["cotenant"] = {rt: dict(ct_miss=float(np.mean(agg(rt, "ct_miss", PERIODIC))), ct_thr_be=float(np.mean(agg(rt, "ct_thr", BEST_EFFORT))))
                         for rt in rts}
        st = [json.loads(l) for l in open(f"{R}/yield3_tl_stats.jsonl")]
        S["modes"] = {rt: {q: float(np.mean([s["gate"][q] / s["gate"]["submitted"] for s in st if s["rt"] == rt]))
                           for q in ("predict", "react", "off", "gated", "forced")} for rt in rts}
    S["platform"] = {rt: {k: (float(max(r[k] for r in runs if r["rt"] == rt)) if k in ("power_max", "tj_max", "mem_used_max", "rss_max", "throttle", "clk_cap")
                              else float(min(r[k] for r in runs if r["rt"] == rt)) if k == "gpu_mhz_min"
                              else float(np.mean([r[k] for r in runs if r["rt"] == rt and r[k] is not None])))
                          for k in ("power", "power_max", "tj_max", "throttle", "clk_cap", "gpu_mhz_min", "mem_used_max", "rss_max", "cooldown_s")}
                     for rt in rts}
    out = f"{R}/y3dev_summary.json" if dev else f"{R}/yield3_summary.json"
    json.dump(S, open(out, "w"), indent=1, default=float)
    for k in S: print(k, json.dumps(S[k], default=float))
