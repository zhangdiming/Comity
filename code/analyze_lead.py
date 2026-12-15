import bisect, glob, gzip, json, os, sys
import numpy as np
from analyze_r4 import phase_rows
from analyze_heldout import paired, steady_rows
from analyze_yield3 import timing, platform, paired_runs, holm, name, PERIODIC, BEST_EFFORT, TASK, HELDOUT

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
OLD, NOY, NEW = "announced2-yield", "announced2-lead", "announced2-yield-lead"
RTS = (OLD, NOY, NEW)


def arrival_rows(files, skip=5.0):

    out = []
    for f in files:
        tr = json.load(gzip.open(f)); m, rt, seed = name(f, tr)
        for ph, v in tr["ct_lat"].items():
            P = tr["phases"][int(ph)]
            if not P.get("gpulat"): continue
            lat = np.array([np.nan if x is None else x for x in v["lat_ms"]])
            rel = np.arange(len(lat)) / float(P["gpulat"].split(":")[1]); x = lat[rel < skip]
            if np.isfinite(x).any():
                out.append(dict(model=m, rt=rt, seed=seed, phase=int(ph), cond=P.get("lat"),
                                ct_p99=float(np.nanpercentile(x, 99)) / tr["alone"][P["lat"]]["ct_p99"]))
    return out


def unprotected(tr):

    b = dict(tr["bounds"]); ctl = tr["ctl"]; phs = sorted(int(k) for k in tr["ct_lat"]); out = {}
    for ph, cr in zip(phs, tr["ct_rel"]):
        rel = [b[ph] + x for x in cr["rel"]]
        if not rel: out[ph] = None; continue
        ty = next((c[0] for c in ctl if c[1] == ph and c[2].endswith("-y")), None)
        out[ph] = 1.0 if ty is None else float(np.mean([t < ty for t in rel]))
    return out


if __name__ == "__main__":
    dev = "--dev" in sys.argv; argv = [x for x in sys.argv[1:] if x != "--dev"]
    tdir = argv[0] if argv else os.path.join(os.path.dirname(os.path.abspath(__file__)), "traces_lead_dev" if dev else "traces_lead")
    files = sorted(glob.glob(f"{tdir}/*.json.gz")); rows, runs, cov = [], [], []
    for f in files:
        rows += phase_rows(f)[0]
        tr = json.load(gzip.open(f)); m, rt, seed = name(f, tr); ev = [e for e in tr["ctl_events"] if len(e) > 1]
        runs.append(dict(model=m, rt=rt, seed=seed, fallbacks=sum(1 for e in ev if e[1] == "fallback"), **platform(tr)))
        un = unprotected(tr)
        for ph, d in timing(tr).items():
            cov.append(dict(model=m, rt=rt, seed=seed, phase=ph, cond=tr["phases"][ph].get("lat"), unprotected=un.get(ph),
                            **{k: v for k, v in d.items() if k != "events"}))
    rts = [rt for rt in RTS if any(r["rt"] == rt for r in runs)]
    S = dict(n_traces=len(files))
    if dev:
        for r in rows: r["ct_p99"] = r.get("ct_p99_ms")
    steady = [] if dev else steady_rows(files); arrival = [] if dev else arrival_rows(files)
    lvl = lambda rs, rt, ph=PERIODIC, sel=lambda r: True: float(np.mean([r["ct_p99"] for r in rs if r["rt"] == rt and r["phase"] in ph
                                                                         and r.get("ct_p99") is not None and sel(r)] or [np.nan]))
    cv = lambda rt, q, ph=PERIODIC: float(np.mean([c[q] for c in cov if c["rt"] == rt and c["phase"] in ph and c[q] is not None] or [np.nan]))
    S["levels"] = {rt: dict(ct_p99=lvl(rows, rt), ct_p99_arrival=lvl(arrival, rt) if arrival else None,
                            ct_p99_steady=lvl(steady, rt) if steady else None,
                            coverage=cv(rt, "coverage"), unprotected=cv(rt, "unprotected"),
                            delay_median=float(np.median([c["delay"] for c in cov if c["rt"] == rt and c["delay"] is not None] or [np.nan])),
                            never_yielded=sum(1 for c in cov if c["rt"] == rt and c["delay"] is None),
                            fallbacks_per_run=float(np.mean([r["fallbacks"] for r in runs if r["rt"] == rt])),
                            miss=float(np.mean([r["miss"] for r in runs if r["rt"] == rt])),
                            miss_max=float(max(r["miss"] for r in runs if r["rt"] == rt)))
                   for rt in rts}
    S["per_phase"] = {rt: {ph: dict(ct_p99=lvl(rows, rt, (ph,)), ct_p99_arrival=lvl(arrival, rt, (ph,)) if arrival else None,
                                    coverage=cv(rt, "coverage", (ph,)), unprotected=cv(rt, "unprotected", (ph,)),
                                    delay=float(np.median([c["delay"] for c in cov if c["rt"] == rt and c["phase"] == ph and c["delay"] is not None] or [np.nan])),
                                    never_yielded=sum(1 for c in cov if c["rt"] == rt and c["phase"] == ph and c["delay"] is None),
                                    fallbacks=int(sum(c["fallbacks"] for c in cov if c["rt"] == rt and c["phase"] == ph)))
                           for ph in PERIODIC} for rt in rts}
    S["per_model"] = {m: {rt: dict(ct_p99=lvl(rows, rt, sel=lambda r, m=m: r["model"] == m),
                                   miss=float(np.mean([r["miss"] for r in runs if r["rt"] == rt and r["model"] == m] or [np.nan])),
                                   fallbacks=float(np.mean([r["fallbacks"] for r in runs if r["rt"] == rt and r["model"] == m] or [np.nan])))
                          for rt in rts} for m in sorted({r["model"] for r in runs})}
    S["per_task_levels"] = {t: {rt: lvl(rows, rt, sel=lambda r, t=t: TASK[r["model"]] == t) for rt in rts} for t in ("det", "seg", "cls")}
    if not dev:
        h1 = paired(rows, NEW, OLD, "ct_p99", PERIODIC)
        h2 = paired(rows, NEW, NOY, "ct_p99", PERIODIC)
        adj = holm([h1["p"], h2["p"]]); h1["p_holm"], h2["p_holm"] = adj
        S["primary"] = dict(H1_lead_vs_nolead=h1, H2_yield_vs_noyield=h2)
        S["secondary"] = {
            "arrival_lead_vs_nolead": paired(arrival, NEW, OLD, "ct_p99", PERIODIC),
            "arrival_yield_vs_noyield": paired(arrival, NEW, NOY, "ct_p99", PERIODIC),
            "steady_lead_vs_nolead": paired(steady, NEW, OLD, "ct_p99", PERIODIC),
            "steady_yield_vs_noyield": paired(steady, NEW, NOY, "ct_p99", PERIODIC),
            "coverage_lead_vs_nolead": paired(cov, NEW, OLD, "coverage", PERIODIC),
            "unprotected_lead_vs_nolead": paired(cov, NEW, OLD, "unprotected", PERIODIC),
            **{f"miss_{lab}_{b}": paired(rows, NEW, b, "miss", ph)
               for lab, ph in (("all", None), ("periodic", PERIODIC)) for b in (NOY, OLD)},
            "fallbacks_lead_vs_nolead": paired_runs(runs, NEW, OLD, "fallbacks"),
            "run_miss_yield_vs_noyield": paired_runs(runs, NEW, NOY, "miss"),
            "run_miss_lead_vs_nolead": paired_runs(runs, NEW, OLD, "miss")}
        S["criterion_met"] = S["levels"][NEW]["miss"] - S["levels"][NOY]["miss"] <= 0.01
        S["criterion_lead_met"] = S["levels"][NEW]["miss"] - S["levels"][OLD]["miss"] <= 0.01
        for lab, rs in (("whole", rows), ("arrival", arrival), ("steady", steady)):
            for a, b in ((NEW, OLD), (NEW, NOY)):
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
    st = [json.loads(l) for l in open(f"{R}/{'lead_dev_stats' if dev else 'lead_tl_stats'}.jsonl")]
    S["modes"] = {rt: {q: float(np.mean([s["gate"][q] / s["gate"]["submitted"] for s in st if s["rt"] == rt]))
                       for q in ("predict", "react", "off", "gated", "forced")} for rt in rts}
    S["platform"] = {rt: {k: (float(max(r[k] for r in runs if r["rt"] == rt)) if k in ("power_max", "tj_max", "mem_used_max", "rss_max", "throttle", "clk_cap")
                              else float(min(r[k] for r in runs if r["rt"] == rt)) if k == "gpu_mhz_min"
                              else float(np.mean([r[k] for r in runs if r["rt"] == rt and r[k] is not None])))
                          for k in ("power", "power_max", "tj_max", "throttle", "clk_cap", "gpu_mhz_min", "mem_used_max", "rss_max", "cooldown_s")}
                     for rt in rts}
    S["power_per_model"] = {m: {rt: float(np.mean([s["power"] for s in st if s["model"] == m and s["rt"] == rt] or [np.nan])) for rt in rts}
                            for m in sorted({s["model"] for s in st})}
    out = f"{R}/lead_dev_summary.json" if dev else f"{R}/lead_summary.json"
    json.dump(S, open(out, "w"), indent=1, default=float)
    for k in S: print(k, json.dumps(S[k], default=float))
