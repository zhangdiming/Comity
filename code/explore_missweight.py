import collections, glob, gzip, json, os
import numpy as np
from scipy.stats import wilcoxon
from analyze_r4 import phase_rows

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results")
TIMELINES = {"main": "traces_r4", "heldout": "traces_heldout", "heavy": "traces_heavy", "duty": "traces_duty",
             "fd_heldout": "traces_fd_heldout", "fd_heavy": "traces_fd_heavy", "fd_duty": "traces_fd_duty",
             "yield1": "traces_yield", "yield2": "traces_yield3", "yield3": "traces_lead", "yield4": "traces_unseen",
             "yield5": "traces_y7", "yield5_yielding": "traces_y7"}
PAIRS = {"main": [("async-best", "oracle-greedy"), ("edgeadart", "oracle-polite"), ("edgeadart", "gradient2"),
                  ("edgeadart", "edgeadart-greedy"), ("edgeadart", "async-nom"), ("edgeadart", "async-best")],
         "heldout": [("edgeadart-typed", "edgeadart")], "heavy": [("edgeadart-typed", "edgeadart")],
         "duty": [("edgeadart-typed", "edgeadart")],
         **{k: [("fixed-design", "edgeadart-typed")] for k in ("fd_heldout", "fd_heavy", "fd_duty")},
         "yield1": [("announced-yield", "announced")], "yield2": [("announced2-yield", "announced2")],
         "yield3": [("announced2-yield-lead", "announced2-yield")], "yield4": [("announced2-yield-lead", "announced2-lead")],
         "yield5": [("announced2-yield2-lead", "announced2-lead")], "yield5_yielding": [("announced2-yield2-lead", "announced2-lead")]}

YIELDS = {m: d["yields"] for m, d in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "y7_rule.json")))["models"].items()}
KEEP = {"yield5_yielding": lambda model: YIELDS[model]}


def run_values(path):
    rows, _ = phase_rows(path)
    tr = json.load(gzip.open(path))
    nph = len([1 for p, _ in tr["bounds"] if p >= 0])
    m = [bool(r["dropped"] or r["lat"] > tr["slo"]) for r in tr["records"] if 0 <= r["phase"] < nph]
    ph = [r["miss"] for r in rows if r["miss"] is not None]
    a = float(np.mean([bool(r["dropped"] or r["lat"] > tr["slo"]) for r in tr["records"]]))
    return rows[0]["model"], rows[0]["rt"], rows[0]["seed"], float(np.mean(ph)), sum(m), len(m), a


def test(a, b):
    ks = sorted(set(a) & set(b)); d = [a[k] - b[k] for k in ks]
    p = float(wilcoxon(d).pvalue) if any(d) else 1.0
    return dict(n=len(ks), mean_diff_points=100 * float(np.mean(d)), lower=int(sum(x < 0 for x in d)), p=p)


if __name__ == "__main__":
    out = {}
    for tl, d in TIMELINES.items():
        runs = collections.defaultdict(dict)
        for f in sorted(glob.glob(os.path.join(HERE, d, "*.json.gz"))):
            model, rt, seed, ph, k, n, a = run_values(f)
            if KEEP.get(tl, lambda m: True)(model): runs[rt][(model, seed)] = (ph, k, n, a)
        res = {}
        for rt, v in sorted(runs.items()):
            res[rt] = dict(n_runs=len(v), phase=100 * float(np.mean([x[0] for x in v.values()])),
                           run=100 * float(np.mean([x[1] / x[2] for x in v.values()])),
                           pooled=100 * sum(x[1] for x in v.values()) / sum(x[2] for x in v.values()),
                           run_with_warmup=100 * float(np.mean([x[3] for x in v.values()])))
        tests = {}
        for a, b in PAIRS[tl]:
            if a in runs and b in runs:
                tests[f"{a} vs {b}"] = {w: test({k: x[i] if i == 0 else x[1] / x[2] for k, x in runs[a].items()},
                                                {k: x[i] if i == 0 else x[1] / x[2] for k, x in runs[b].items()})
                                        for w, i in (("phase", 0), ("run", 1))}
        out[tl] = dict(runtimes=res, run_tests=tests)
        print(tl)
        for rt, x in sorted(res.items(), key=lambda kv: kv[1]["phase"]):
            print(f"  {rt:24s} runs {x['n_runs']:3d}  phase {x['phase']:.3f}%  run {x['run']:.3f}%  pooled {x['pooled']:.3f}%  run+warm-up {x['run_with_warmup']:.3f}%")
        for k, v in tests.items():
            print(f"  {k:36s} " + "  ".join(f"{w}: {t['mean_diff_points']:+.3f} pts, lower {t['lower']}/{t['n']}, p={t['p']:.2g}"
                                            for w, t in v.items()))
    json.dump(out, open(os.path.join(R, "missweight_exploratory.json"), "w"), indent=1)
