import glob, gzip, json, os, sys
import numpy as np
from analyze_r4 import phase_rows
from analyze_heldout import paired
from analyze_yield3 import timing, platform, paired_runs, holm, name, PERIODIC, BEST_EFFORT
from analyze_unseen import split_rows, release_times, phase_hints

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
YES, NO = "announced2-yield2-lead", "announced2-lead"
RTS = (YES, NO)
Y7 = ("lat_n1", "lat_n2", "lat_n3", "lat_n4", "lat_n5")
ORIG = ("yolo11n", "mobilenetv3_small", "efficientnet_lite0", "yolov8n", "yolo11n_seg", "deit_tiny")
NEWM = ("yolov8s", "yolo11s")
TASK = dict(yolo11n="det", yolov8n="det", yolov8s="det", yolo11s="det", yolo11n_seg="seg", mobilenetv3_small="cls",
            efficientnet_lite0="cls", deit_tiny="cls")
LOAD = {1: 0.6, 3: 0.35, 5: 0.8, 6: 0.6, 8: 0.6}


def tight_rows(files):

    out = []
    for f in files:
        tr = json.load(gzip.open(f)); m, rt, seed = name(f, tr)
        for ph, x in release_times(tr).items():
            P = tr["phases"][ph]; a = tr["alone"][P["lat"]]["ct_p99"]; per = 1e3 / float(P["gpulat"].split(":")[1])
            lat = np.nan_to_num(x["lat"], nan=1e9)
            if len(lat):
                out.append(dict(model=m, rt=rt, seed=seed, phase=ph, cond=P["lat"], late2=float(np.mean(lat > 2 * a)),
                                late_period=float(np.mean(lat > per))))
    return out


def smoke(files):
    for f in files:
        tr = json.load(gzip.open(f)); m, rt, seed = name(f, tr)
        for ph, x in release_times(tr).items():
            P = tr["phases"][ph]; hz = float(P["gpulat"].split(":")[1])
            print(os.path.basename(f), ph, P["lat"], "announcements", len(phase_hints(tr, ph, x)), "of 1",
                  "releases", len(x["t"]), "expected about", round(hz * (x["end"] - x["start"])), "ytable", tr.get("ytable"))
    for r in map(json.loads, open(f"{R}/alone_y7_smoke.jsonl")): print("alone", r["cond"], "releases", r["ct_n"], "announcements", len(r["announced"]))
    for r in map(json.loads, open(f"{R}/y7_smoke_stats.jsonl")):
        print("stats", r["model"], r["rt"], "fallbacks", r["fallbacks"], "gate", {k: r["gate"].get(k) for k in ("submitted", "predict", "react", "off", "gated", "forced", "qforced")})


if __name__ == "__main__":
    sm = "--smoke" in sys.argv; argv = [x for x in sys.argv[1:] if x != "--smoke"]
    tdir = argv[0] if argv else os.path.join(os.path.dirname(os.path.abspath(__file__)), "traces_y7_smoke" if sm else "traces_y7")
    files = sorted(glob.glob(f"{tdir}/*.json.gz"))
    if sm: smoke(files); sys.exit(0)
    rule = json.load(open(f"{R}/y7_rule.json"))["models"]; yields = {m: d["yields"] for m, d in rule.items()}
    rows, runs, cov = [], [], []
    for f in files:
        rows += phase_rows(f)[0]
        tr = json.load(gzip.open(f)); m, rt, seed = name(f, tr); ev = [e for e in tr["ctl_events"] if len(e) > 1]
        runs.append(dict(model=m, rt=rt, seed=seed, fallbacks=sum(1 for e in ev if e[1] == "fallback"), **platform(tr)))
        for ph, d in timing(tr).items():
            cov.append(dict(model=m, rt=rt, seed=seed, phase=ph, cond=tr["phases"][ph].get("lat"),
                            **{k: v for k, v in d.items() if k != "events"}))
    arrival, steady = split_rows(files); tight = tight_rows(files)

    final = [dict(r, rt="final") for r in rows if r["rt"] == (YES if yields[r["model"]] else NO)]
    final_runs = [dict(r, rt="final") for r in runs if r["rt"] == (YES if yields[r["model"]] else NO)]
    S = dict(n_traces=len(files), rule=rule)
    per = lambda rs, rt, sel=lambda r: True: [r for r in rs if r["rt"] == rt and r["phase"] in PERIODIC and sel(r)]
    lvl = lambda rs, rt, q="ct_p99", sel=lambda r: True: float(np.mean([r[q] for r in per(rs, rt, sel) if r.get(q) is not None] or [np.nan]))
    of = lambda ct: (lambda r: r["cond"] == ct)
    mods = lambda ms: (lambda r: r["model"] in ms)
    on = lambda r: yields[r["model"]]
    S["levels"] = {rt: dict(all=lvl(rows + final, rt), orig=lvl(rows + final, rt, sel=mods(ORIG)), new=lvl(rows + final, rt, sel=mods(NEWM)),
                            orig_yielding=lvl(rows + final, rt, sel=lambda r: r["model"] in ORIG and on(r)),
                            new_yielding=lvl(rows + final, rt, sel=lambda r: r["model"] in NEWM and on(r)),
                            miss=float(np.mean([r["miss"] for r in runs + final_runs if r["rt"] == rt])),
                            miss_max=float(max(r["miss"] for r in runs + final_runs if r["rt"] == rt)),
                            fallbacks_per_run=float(np.mean([r["fallbacks"] for r in runs + final_runs if r["rt"] == rt])))
                   for rt in RTS + ("final",)}
    o = [m for m in ORIG if yields.get(m)]; n = [m for m in NEWM if yields.get(m)]
    prim = {"H1_orig_yielding": paired(rows, YES, NO, "ct_p99", PERIODIC, mods(o))}
    if n: prim["H2_new_yielding"] = paired(rows, YES, NO, "ct_p99", PERIODIC, mods(n))
    prim = {k: v for k, v in prim.items() if v is not None}
    for k, adj in zip(list(prim), holm([prim[k]["p"] for k in prim])): prim[k]["p_holm"] = adj
    S["primary"] = prim
    S["final_vs_no"] = {g: paired(rows + final, "final", NO, "ct_p99", PERIODIC, mods(ms)) for g, ms in (("all", ORIG + NEWM), ("orig", ORIG), ("new", NEWM))}
    S["check"] = {}
    for m in ORIG + NEWM:
        t = paired(rows, YES, NO, "ct_p99", PERIODIC, mods((m,)))
        if t is None: continue
        helps = t["mean_diff"] < 0 and t["p"] < 0.05
        S["check"][m] = dict(yields=yields[m], helps=helps, right=helps == yields[m], **t,
                             miss_yes=float(np.mean([r["miss"] for r in runs if r["rt"] == YES and r["model"] == m])),
                             miss_no=float(np.mean([r["miss"] for r in runs if r["rt"] == NO and r["model"] == m])))
    on_runs = lambda rt: [r["miss"] for r in runs if r["rt"] == rt and yields[r["model"]]]
    S["criterion"] = dict(miss_yes=float(np.mean(on_runs(YES))), miss_no=float(np.mean(on_runs(NO))),
                          met=float(np.mean(on_runs(YES))) - float(np.mean(on_runs(NO))) <= 0.01)
    pc = {ct: paired(rows, YES, NO, "ct_p99", PERIODIC, lambda r, ct=ct: r["cond"] == ct and on(r)) for ct in Y7}
    for ct, adj in zip(Y7, holm([pc[ct]["p"] for ct in Y7])): pc[ct]["p_holm"] = adj
    S["secondary"] = {
        "per_cotenant_yielding": pc,
        "all_models": paired(rows, YES, NO, "ct_p99", PERIODIC),
        **{f"{lab}_yielding": paired(rs, YES, NO, "ct_p99", PERIODIC, on) for lab, rs in (("arrival", arrival), ("steady", steady))},
        "per_load_yielding": {str(L): paired(rows, YES, NO, "ct_p99", PERIODIC, lambda r, L=L: on(r) and LOAD[r["phase"]] == L) for L in (0.35, 0.6, 0.8)},
        "per_task": {t: paired(rows, YES, NO, "ct_p99", PERIODIC, lambda r, t=t: TASK[r["model"]] == t) for t in ("det", "seg", "cls")},
        "miss_periodic_yielding": paired(rows, YES, NO, "miss", PERIODIC, on),
        "run_miss": paired_runs(runs, YES, NO, "miss"), "fallbacks_per_run": paired_runs(runs, YES, NO, "fallbacks"),
        "late2_yielding": paired(tight, YES, NO, "late2", PERIODIC, on), "late_period_yielding": paired(tight, YES, NO, "late_period", PERIODIC, on)}
    S["per_model"] = {m: {rt: dict(ct_p99=lvl(rows, rt, sel=mods((m,))), miss=float(np.mean([r["miss"] for r in runs if r["rt"] == rt and r["model"] == m] or [np.nan])),
                                   late2=lvl(tight, rt, "late2", mods((m,))), late_period=lvl(tight, rt, "late_period", mods((m,))))
                          for rt in RTS} for m in ORIG + NEWM}
    S["per_cotenant_load"] = {ct: {str(L): {rt: lvl(rows, rt, sel=lambda r, ct=ct, L=L: r["cond"] == ct and LOAD[r["phase"]] == L) for rt in RTS}
                                   for L in (0.35, 0.6, 0.8)} for ct in Y7}
    S["tight"] = {rt: dict(late2=lvl(tight + [dict(r, rt="final") for r in tight if r["rt"] == (YES if yields[r["model"]] else NO)], rt, "late2"),
                           late_period=lvl(tight + [dict(r, rt="final") for r in tight if r["rt"] == (YES if yields[r["model"]] else NO)], rt, "late_period"))
                  for rt in RTS + ("final",)}

    S["own_miss_2pct"] = {rt: dict(phases=float(np.mean([r["miss"] <= 0.02 for r in per(rows + final, rt) if r.get("miss") is not None])),
                                   runs=float(np.mean([r["miss"] <= 0.02 for r in runs + final_runs if r["rt"] == rt])),
                                   worst_phase=float(max(r["miss"] for r in per(rows + final, rt) if r.get("miss") is not None)))
                          for rt in RTS + ("final",)}
    S["coverage"] = {rt: dict(coverage=float(np.mean([c["coverage"] for c in cov if c["rt"] == rt and c["phase"] in PERIODIC and c.get("coverage") is not None] or [np.nan])),
                              never_yielded=sum(1 for c in cov if c["rt"] == rt and c["phase"] in PERIODIC and c.get("delay") is None))
                     for rt in RTS}
    st = [json.loads(l) for l in open(f"{R}/y7_tl_stats.jsonl")]
    S["modes"] = {rt: {grp: {q: float(np.mean([s["gate"].get(q, 0) / s["gate"]["submitted"] for s in st if s["rt"] == rt and s["model"] in ms] or [np.nan]))
                             for q in ("predict", "react", "off", "gated", "forced", "qforced")}
                       for grp, ms in (("all", ORIG + NEWM), ("orig", ORIG), ("new", NEWM))} for rt in RTS}
    S["best_effort_thr"] = {rt: float(np.mean([r["ct_thr"] for r in rows if r["rt"] == rt and r["phase"] in BEST_EFFORT
                                              and r.get("ct_thr") is not None] or [np.nan])) for rt in RTS}
    S["platform"] = {rt: {k: (float(max(r[k] for r in runs if r["rt"] == rt)) if k in ("power_max", "tj_max", "mem_used_max", "rss_max", "throttle", "clk_cap")
                              else float(min(r[k] for r in runs if r["rt"] == rt)) if k == "gpu_mhz_min"
                              else float(np.mean([r[k] for r in runs if r["rt"] == rt and r[k] is not None])))
                          for k in ("power", "power_max", "tj_max", "throttle", "clk_cap", "gpu_mhz_min", "mem_used_max", "rss_max", "cooldown_s")}
                     for rt in RTS}
    S["alone"] = {}
    for f in sorted(glob.glob(f"{R}/alone_y7_*.jsonl")):
        if f.endswith("_smoke.jsonl"): continue
        for r in map(json.loads, open(f)):
            S["alone"].setdefault(r["cond"], []).append(dict(model=r["model"], ct_p99=r["ct_p99"], ct_p50=r["ct_p50"], gpu_load=r["gpu_load"]))
    json.dump(S, open(f"{R}/y7_summary.json", "w"), indent=1, default=float)
    print(json.dumps(dict(levels=S["levels"], primary=S["primary"], final_vs_no=S["final_vs_no"],
                          check={m: {k: v for k, v in d.items() if k in ("yields", "helps", "right", "mean_diff", "p", "lower", "n", "miss_yes", "miss_no")} for m, d in S["check"].items()},
                          criterion=S["criterion"]), indent=1, default=float))
