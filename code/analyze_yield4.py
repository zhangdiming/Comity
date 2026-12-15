import bisect, glob, gzip, json, os, sys
import numpy as np
from analyze_r4 import phase_rows
from analyze_heldout import paired, steady_rows
from analyze_yield3 import timing, platform, paired_runs, holm, name, PERIODIC, BEST_EFFORT, TASK, HELDOUT

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
OLD, NOY, NEW = "announced2-yield", "announced3", "announced3-yield"
RTS = (OLD, NOY, NEW)


def holds(tr):

    b = dict(tr["bounds"]); phs = sorted(int(k) for k in tr["ct_lat"]); out = {}
    if not phs: return out
    t_abs0 = tr["ct_rel"][0]["t0"] - b[phs[0]]
    ev = [(e[0] - t_abs0, *e[1:]) for e in tr["ctl_events"] if len(e) > 1]
    iv = []
    for i, e in enumerate(ev):
        if e[1] == "fallback":
            nxt = next((x[0] for x in ev[i + 1:] if x[1] in ("announced", "reset")), np.inf)
            iv.append((e[0], min(nxt, e[0] + 10.0)))
    for ph, cr in zip(phs, tr["ct_rel"]):
        t0 = b[ph]; t1 = b.get(ph + 1, tr["duration"]); rel = [t0 + x for x in cr["rel"]]
        inh = [any(s <= t < e for s, e in iv) for t in rel]
        out[ph] = dict(hold=float(np.mean(inh)) if rel else None,
                       lengths=[round(e - s, 2) for s, e in iv if t0 <= s < t1])
    return out


if __name__ == "__main__":
    dev = "--dev" in sys.argv; argv = [x for x in sys.argv[1:] if x != "--dev"]
    tdir = argv[0] if argv else os.path.join(os.path.dirname(os.path.abspath(__file__)), "traces_y4dev" if dev else "traces_yield4")
    files = sorted(glob.glob(f"{tdir}/*.json.gz")); rows, runs, cov = [], [], []
    for f in files:
        rows += phase_rows(f)[0]
        tr = json.load(gzip.open(f)); m, rt, seed = name(f, tr); ev = [e for e in tr["ctl_events"] if len(e) > 1]
        runs.append(dict(model=m, rt=rt, seed=seed, fallbacks=sum(1 for e in ev if e[1] == "fallback"),
                         recovered=sum(1 for e in ev if e[1] == "recovered"), **platform(tr)))
        hs = holds(tr)
        for ph, d in timing(tr).items():
            cov.append(dict(model=m, rt=rt, seed=seed, phase=ph, cond=tr["phases"][ph].get("lat"),
                            hold=hs[ph]["hold"], hold_lengths=hs[ph]["lengths"], **{k: v for k, v in d.items() if k != "events"}))
    rts = [rt for rt in RTS if any(r["rt"] == rt for r in runs)]
    S = dict(n_traces=len(files))
    if dev:
        for r in rows: r["ct_p99"] = r.get("ct_p99_ms")
    steady = [] if dev else steady_rows(files)
    lvl = lambda rs, rt, ph=PERIODIC, sel=lambda r: True: float(np.mean([r["ct_p99"] for r in rs if r["rt"] == rt and r["phase"] in ph
                                                                         and r.get("ct_p99") is not None and sel(r)] or [np.nan]))
    cv = lambda rt, q, ph=PERIODIC: float(np.mean([c[q] for c in cov if c["rt"] == rt and c["phase"] in ph and c[q] is not None] or [np.nan]))
    S["levels"] = {rt: dict(ct_p99=lvl(rows, rt), ct_p99_steady=lvl(steady, rt) if steady else None,
                            coverage=cv(rt, "coverage"), hold=cv(rt, "hold"),
                            delay_median=float(np.median([c["delay"] for c in cov if c["rt"] == rt and c["delay"] is not None] or [np.nan])),
                            never_yielded=sum(1 for c in cov if c["rt"] == rt and c["delay"] is None),
                            fallbacks_per_run=float(np.mean([r["fallbacks"] for r in runs if r["rt"] == rt])),
                            recovered_per_run=float(np.mean([r["recovered"] for r in runs if r["rt"] == rt])),
                            hold_length_median=float(np.median([x for c in cov if c["rt"] == rt for x in c["hold_lengths"]] or [np.nan])),
                            miss=float(np.mean([r["miss"] for r in runs if r["rt"] == rt])),
                            miss_max=float(max(r["miss"] for r in runs if r["rt"] == rt)))
                   for rt in rts}
    S["per_phase"] = {rt: {ph: dict(ct_p99=lvl(rows, rt, (ph,)), coverage=cv(rt, "coverage", (ph,)), hold=cv(rt, "hold", (ph,)),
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
        S["primary"] = dict(H1_new_vs_old_yield=h1, H2_yield_vs_noyield=h2)
        S["secondary"] = {
            "steady_new_vs_old_yield": paired(steady, NEW, OLD, "ct_p99", PERIODIC),
            "steady_yield_vs_noyield": paired(steady, NEW, NOY, "ct_p99", PERIODIC),
            "coverage_new_vs_old_yield": paired(cov, NEW, OLD, "coverage", PERIODIC),
            "hold_new_vs_old_yield": paired(cov, NEW, OLD, "hold", PERIODIC),
            **{f"miss_{lab}_{b}": paired(rows, NEW, b, "miss", ph)
               for lab, ph in (("all", None), ("periodic", PERIODIC)) for b in (NOY, OLD)},
            "fallbacks_new_vs_old_yield": paired_runs(runs, NEW, OLD, "fallbacks"),
            "run_miss_new_yield_vs_noyield": paired_runs(runs, NEW, NOY, "miss"),
            "run_miss_new_yield_vs_old_yield": paired_runs(runs, NEW, OLD, "miss")}
        S["criterion_met"] = S["levels"][NEW]["miss"] - S["levels"][NOY]["miss"] <= 0.01
        for lab, rs in (("whole", rows), ("steady", steady)):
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
    st = [json.loads(l) for l in open(f"{R}/{'y4dev_stats' if dev else 'yield4_tl_stats'}.jsonl")]
    S["modes"] = {rt: {q: float(np.mean([s["gate"][q] / s["gate"]["submitted"] for s in st if s["rt"] == rt]))
                       for q in ("predict", "react", "off", "gated", "forced")} for rt in rts}
    S["platform"] = {rt: {k: (float(max(r[k] for r in runs if r["rt"] == rt)) if k in ("power_max", "tj_max", "mem_used_max", "rss_max", "throttle", "clk_cap")
                              else float(min(r[k] for r in runs if r["rt"] == rt)) if k == "gpu_mhz_min"
                              else float(np.mean([r[k] for r in runs if r["rt"] == rt and r[k] is not None])))
                          for k in ("power", "power_max", "tj_max", "throttle", "clk_cap", "gpu_mhz_min", "mem_used_max", "rss_max", "cooldown_s")}
                     for rt in rts}
    S["power_per_model"] = {m: {rt: float(np.mean([s["power"] for s in st if s["model"] == m and s["rt"] == rt] or [np.nan])) for rt in rts}
                            for m in sorted({s["model"] for s in st})}
    out = f"{R}/y4dev_summary.json" if dev else f"{R}/yield4_summary.json"
    json.dump(S, open(out, "w"), indent=1, default=float)
    for k in S: print(k, json.dumps(S[k], default=float))
