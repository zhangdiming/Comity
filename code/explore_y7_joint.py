import glob, json, os, sys
from multiprocessing import Pool
import numpy as np
from analyze_r4 import phase_rows
from analyze_stats import test
from analyze_yield3 import paired_runs, name, PERIODIC
from analyze_y7 import YES, NO, ORIG, NEWM, LOAD
import gzip

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def one(f):
    tr = json.load(gzip.open(f)); m, rt, seed = name(f, tr)
    run = dict(model=m, rt=rt, seed=seed, miss=float(np.mean([r["dropped"] or r["lat"] > tr["slo"] for r in tr["records"]])))
    return phase_rows(f)[0], run


if __name__ == "__main__":
    tdir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "traces_y7")
    files = sorted(glob.glob(f"{tdir}/*.json.gz"))
    with Pool(8) as pool: out = pool.map(one, files)
    rows = [r for rs, _ in out for r in rs]; runs = [run for _, run in out]
    yields = {m: d["yields"] for m, d in json.load(open(f"{R}/y7_rule.json"))["models"].items()}
    o = [m for m in ORIG if yields[m]]; n = [m for m in NEWM if yields[m]]
    S = {"run_level": {"H1_orig_yielding": test(rows, YES, NO, "ct_p99", PERIODIC, lambda r: r["model"] in o),
                       "H2_new_yielding": test(rows, YES, NO, "ct_p99", PERIODIC, lambda r: r["model"] in n)}}
    per = [r for r in rows if r["phase"] in PERIODIC]
    sel = lambda m: YES if yields[m] else NO
    J, C = {}, dict(pairs=0, lower=0, both_ok=0, both_over=0, crossed_up=0, crossed_down=0, crossed_up_pairs=[], both_over_pairs=[])
    for m in ORIG + NEWM:
        J[m] = {}
        for L in (0.35, 0.6, 0.8):
            g = lambda rt: [r for r in per if r["model"] == m and r["rt"] == rt and LOAD[r["phase"]] == L]
            d = {}
            for lab, rt in (("yes", YES), ("no", NO), ("final", sel(m))):
                rs = g(rt)
                d[lab] = dict(ct_p99=float(np.mean([r["ct_p99"] for r in rs if r.get("ct_p99") is not None])),
                              miss=float(np.mean([r["miss"] for r in rs])), ok2=float(np.mean([r["miss"] <= 0.02 for r in rs])), n=len(rs))
            J[m][str(L)] = d
            if yields[m]:
                C["pairs"] += 1; C["lower"] += d["yes"]["ct_p99"] < d["no"]["ct_p99"]
                a, b = d["yes"]["miss"] <= 0.02, d["no"]["miss"] <= 0.02
                k = "both_ok" if a and b else "both_over" if not a and not b else "crossed_up" if b else "crossed_down"
                C[k] += 1
                if k in ("crossed_up", "both_over"):
                    C[k + "_pairs"].append(dict(model=m, load=L, miss_yes=round(d["yes"]["miss"], 4), miss_no=round(d["no"]["miss"], 4),
                                                ct_yes=round(d["yes"]["ct_p99"], 3), ct_no=round(d["no"]["ct_p99"], 3)))
    S["joint"], S["counts"] = J, C
    fr = [dict(r, rt="final") for r in runs if r["rt"] == sel(r["model"])]
    S["final_run_miss"] = dict(final=float(np.mean([r["miss"] for r in fr])), no=float(np.mean([r["miss"] for r in runs if r["rt"] == NO])),
                               yes=float(np.mean([r["miss"] for r in runs if r["rt"] == YES])), test=paired_runs(runs + fr, "final", NO, "miss"))
    print(json.dumps({k: S[k] for k in ("run_level", "counts", "final_run_miss")}, indent=1, default=float))
    json.dump(S, open(f"{R}/y7_joint_exploratory.json", "w"), indent=1, default=float)
