import collections, glob, gzip, json, os, sys
import numpy as np
from analyze_r4 import phase_rows
from analyze_heldout import paired, steady_rows

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
TDIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "traces_yield")
PERIODIC, BEST_EFFORT = (1, 3, 5, 6, 8), (2, 7)
RTS = ("edgeadart-typed", "announced", "announced-yield", "announced-react")


def gate_rows(path):

    tr = json.load(gzip.open(path)); m = tr["args"]["model"]
    rt, seed = os.path.basename(path)[len(m) + 1:-8].rsplit("_s", 1); by = collections.defaultdict(list)
    for r in tr["records"]: by[r["phase"]].append(r["stages"])
    out = []
    for ph, st in by.items():
        w = [s["gate"] - s["gate0"] for s in st if "gate" in s and "gate0" in s]
        out.append(dict(model=m, rt=rt, seed=int(seed), phase=ph, waited=float(np.mean([x > 1e-4 for x in w])) if w else None,
                        wait_ms=float(np.mean([x for x in w if x > 1e-4]) * 1e3) if any(x > 1e-4 for x in w) else 0.0,
                        forced=float(np.mean(["forced" in s for s in st])) if st else None,
                        fallbacks=sum(1 for e in tr["ctl_events"] if len(e) > 1 and e[1] == "fallback")))
    return out


if __name__ == "__main__":
    files = sorted(glob.glob(f"{TDIR}/*.json.gz")); rows, gates = [], []
    for f in files:
        rs, _ = phase_rows(f); rows += rs; gates += gate_rows(f)
    S = dict(n_traces=len(files)); steady = steady_rows(files)
    S["primary"] = paired(rows, "announced-yield", "announced", "ct_p99", PERIODIC)
    S["secondary"] = {
        "yield_vs_react_ct_p99": paired(rows, "announced-yield", "announced-react", "ct_p99", PERIODIC),
        "announced_vs_typed_ct_p99": paired(rows, "announced", "edgeadart-typed", "ct_p99", PERIODIC),
        "yield_vs_typed_ct_p99": paired(rows, "announced-yield", "edgeadart-typed", "ct_p99", PERIODIC),
        "yield_vs_announced_steady": paired(steady, "announced-yield", "announced", "ct_p99", PERIODIC),
        "yield_vs_react_steady": paired(steady, "announced-yield", "announced-react", "ct_p99", PERIODIC),
        **{f"miss_{lab}_{b}": paired(rows, "announced-yield", b, "miss", ph)
           for lab, ph in (("all", None), ("periodic", PERIODIC)) for b in ("announced", "edgeadart-typed")}}
    run_miss = collections.defaultdict(dict)
    for f in files:
        tr = json.load(gzip.open(f)); m = tr["args"]["model"]; rt, seed = os.path.basename(f)[len(m) + 1:-8].rsplit("_s", 1)
        run_miss[rt][(m, int(seed))] = float(np.mean([r["dropped"] or r["lat"] > tr["slo"] for r in tr["records"]]))
    S["run_miss"] = {rt: dict(mean=float(np.mean(list(v.values()))), max=float(max(v.values())), n=len(v)) for rt, v in run_miss.items()}
    S["per_cotenant"] = {ct: paired(rows, "announced-yield", "announced", "ct_p99", PERIODIC, lambda r, ct=ct: r["cond"] == ct)
                         for ct in sorted({r["cond"] for r in rows if r["phase"] in PERIODIC})}
    S["per_model"] = {m: {rt: float(np.mean([r["ct_p99"] for r in rows if r["model"] == m and r["rt"] == rt
                                            and r["phase"] in PERIODIC and r.get("ct_p99") is not None]))
                          for rt in RTS if any(r["rt"] == rt and r["model"] == m for r in rows)}
                      for m in sorted({r["model"] for r in rows})}
    agg = lambda rt, q, ph: [r[q] for r in rows if r["rt"] == rt and r["phase"] in ph and r.get(q) is not None]
    S["per_rt"] = {rt: dict(ct_p99=float(np.mean(agg(rt, "ct_p99", PERIODIC))), ct_miss=float(np.mean(agg(rt, "ct_miss", PERIODIC))),
                            miss_periodic=float(np.mean(agg(rt, "miss", PERIODIC))), ct_thr_be=float(np.mean(agg(rt, "ct_thr", BEST_EFFORT))),
                            power=float(np.mean(agg(rt, "power", range(10)))))
                   for rt in RTS if any(r["rt"] == rt for r in rows)}
    S["gate"] = {rt: {q: float(np.mean([g[q] for g in gates if g["rt"] == rt and g["phase"] in PERIODIC and g[q] is not None]))
                      for q in ("waited", "wait_ms", "forced")} | dict(fallbacks=int(sum(g["fallbacks"] for g in gates if g["rt"] == rt and g["phase"] == 0)))
                 for rt in RTS if any(g["rt"] == rt for g in gates)}
    json.dump(S, open(f"{R}/yield_tl_summary.json", "w"), indent=1)
    for k in ("n_traces", "primary", "secondary", "run_miss", "per_cotenant", "per_rt", "gate"): print(k, json.dumps(S[k]))
