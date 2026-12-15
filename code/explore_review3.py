import collections, glob, gzip, json, os
from multiprocessing import Pool
import numpy as np
from scipy import stats
from analyze_r4 import phase_rows
from analyze_stats import test

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
PERIODIC = (1, 3, 5, 6, 8)
LOAD = {1: 0.6, 3: 0.35, 5: 0.8, 6: 0.6, 8: 0.6}
MODELS6 = ("deit_tiny", "efficientnet_lite0", "mobilenetv3_small", "yolo11n", "yolo11n_seg", "yolov8n")
DEV = ("efficientnet_lite0", "mobilenetv3_small", "yolo11n", "yolov8n")
NEWM = ("yolov8s", "yolo11s")
PLAIN, DEPART = ("lat_fast", "lat_vit", "lat_slow"), ("lat_jit", "lat_pair")
rng = np.random.default_rng(20261030)
B = 10000


def one(f):
    tr = json.load(gzip.open(f)); m = tr["args"]["model"]
    rt, seed = os.path.basename(f)[len(m) + 1:-8].rsplit("_s", 1)
    miss = float(np.mean([r["dropped"] or r["lat"] > tr["slo"] for r in tr["records"]]))
    return phase_rows(f)[0], dict(model=m, rt=rt, seed=int(seed), miss=miss)


def load_dir(d):
    with Pool(8) as pool: out = pool.map(one, sorted(glob.glob(f"{HERE}/{d}/*.json.gz")))
    return [r for rs, _ in out for r in rs], [x for _, x in out]


def diffs(rows, a, b, m, phases, sel):
    key = lambda r: (r["model"], r["seed"], r["phase"])
    ok = lambda r: r.get(m) is not None and r["phase"] in phases and sel(r)
    A = {key(r): r[m] for r in rows if r["rt"] == a and ok(r)}; Bm = {key(r): r[m] for r in rows if r["rt"] == b and ok(r)}
    return {k: A[k] - Bm[k] for k in sorted(set(A) & set(Bm))}


def icc(d):

    g = collections.defaultdict(list)
    for k, v in d.items(): g[k[:2]].append(v)
    groups = [np.array(v) for v in g.values() if len(v) >= 2]
    n, N = len(groups), sum(len(x) for x in groups); grand = np.concatenate(groups).mean()
    msb = sum(len(x) * (x.mean() - grand) ** 2 for x in groups) / (n - 1)
    msw = sum(((x - x.mean()) ** 2).sum() for x in groups) / (N - n)
    k0 = (N - sum(len(x) ** 2 for x in groups) / N) / (n - 1)
    r = (msb - msw) / (msb + (k0 - 1) * msw)
    return dict(icc=float(r), k=float(k0), design_effect=float(1 + (k0 - 1) * r))


def run_means(d):
    g = collections.defaultdict(list)
    for k, v in d.items(): g[k[:2]].append(v)
    return {k: float(np.mean(v)) for k, v in g.items()}


def boot_mean(x, q=(2.5, 97.5)):
    x = np.asarray(x, float); idx = rng.integers(0, len(x), (B, len(x)))
    return [float(v) for v in np.percentile(x[idx].mean(1), q)]


def t_ci(x, one_sided=False):
    x = np.asarray(x, float); n = len(x); se = x.std(ddof=1) / np.sqrt(n)
    if one_sided: return float(x.mean() + stats.t.ppf(0.95, n - 1) * se)
    h = stats.t.ppf(0.975, n - 1) * se; return [float(x.mean() - h), float(x.mean() + h)]


def primary(rows, a, b, sel, m="ct_p99", phases=PERIODIC):
    t = test(rows, a, b, m, phases, sel); d = diffs(rows, a, b, m, phases, sel); rm = list(run_means(d).values())
    return dict(n=t["n"], mean=t["mean"], p=t["p"], n_runs=t["n_runs"], runs_lower=t["runs_lower"], p_run=t["p_run"],
                run_ci=boot_mean(rm), ci_seeds=t["ci_seeds"], **icc(d))


def per_model(rows, a, b, models, m="ct_p99", phases=PERIODIC):
    out = {}
    for x in models:
        rm = list(run_means(diffs(rows, a, b, m, phases, lambda r, x=x: r["model"] == x)).values())
        if len(rm) >= 2: out[x] = dict(n_runs=len(rm), mean=float(np.mean(rm)), t_ci=t_ci(rm), runs_lower=int(sum(v < 0 for v in rm)))
    return out


def group(rows, a, b, models):
    rm = list(run_means(diffs(rows, a, b, "ct_p99", PERIODIC, lambda r: r["model"] in models)).values())
    return dict(n_runs=len(rm), mean=float(np.mean(rm)), t_ci=t_ci(rm), boot_ci=boot_mean(rm), runs_lower=int(sum(v < 0 for v in rm)),
                p_run=float(stats.wilcoxon(rm).pvalue))


def own_cost(runs, a, b, sel=lambda r: True):
    A = {(r["model"], r["seed"]): r["miss"] for r in runs if r["rt"] == a and sel(r)}
    Bm = {(r["model"], r["seed"]): r["miss"] for r in runs if r["rt"] == b and sel(r)}
    d = np.array([A[k] - Bm[k] for k in sorted(set(A) & set(Bm))])
    return dict(n_runs=len(d), mean_a=float(np.mean([A[k] for k in A if k in Bm])), mean_b=float(np.mean([Bm[k] for k in Bm if k in A])),
                diff=float(d.mean()), ub95_boot=boot_mean(d, (95,))[0], ub95_t=t_ci(d, True), margin=0.01)


def per_load(rows, arms, models):

    out = {}
    for m in models:
        out[m] = {}
        for L in (0.35, 0.6, 0.8):
            out[m][str(L)] = {}
            for lab, rt in arms.items():
                xs = [r["miss"] for r in rows if r["model"] == m and r["rt"] == rt and r["phase"] in PERIODIC and LOAD[r["phase"]] == L]
                out[m][str(L)][lab] = float(np.mean(xs)) if xs else None
    return out


def cell_tests():
    out = {}
    for name, f, arms in (("cell1", "yield_cells_summary.json", (("yield", "typed"), ("predict", "typed"))),
                          ("cell2", "yield6_summary.json", (("yield2", "typed"), ("yield", "typed"), ("mps-low", "typed"), ("aimd", "typed")))):
        cells = json.load(open(f"{R}/{f}"))["cells"]; res = {}
        by = collections.defaultdict(dict)
        for k, v in cells.items():
            m, ct, L, arm = k.split("|"); by[(m, ct, L)][arm] = v["miss"]
        for a, b in arms:
            ks = sorted(k for k in by if a in by[k] and b in by[k]); d = np.array([by[k][a] - by[k][b] for k in ks])
            idx = rng.integers(0, len(d), (B, len(d)))
            models = sorted({k[0] for k in ks}); dm = {m: d[[i for i, k in enumerate(ks) if k[0] == m]] for m in models}
            mi = rng.integers(0, len(models), (B, len(models)))
            mb = np.array([np.concatenate([dm[models[j]] for j in row]).mean() for row in mi])
            res[f"{a}-vs-{b}"] = dict(n_cells=len(d), mean_a=float(np.mean([by[k][a] for k in ks])), mean_b=float(np.mean([by[k][b] for k in ks])),
                                      diff=float(d.mean()), ub95_cells=float(np.percentile(d[idx].mean(1), 95)),
                                      ub95_models=float(np.percentile(mb, 95)), margin=0.01)
        arms_all = sorted({a for k in by for a in by[k]})
        pl = {}
        for m in sorted({k[0] for k in by}):
            pl[m] = {}
            for L in sorted({k[2] for k in by if k[0] == m}):
                pl[m][L] = {a: float(np.mean([by[k][a] for k in by if k[0] == m and k[2] == L and a in by[k]])) for a in arms_all
                            if any(a in by[k] for k in by if k[0] == m and k[2] == L)}
                pl[m][L]["n_cells"] = sum(1 for k in by if k[0] == m and k[2] == L)
        res["per_model_load"] = pl
        out[name] = res
    return out


def check_loo():
    rule = json.load(open(f"{R}/y7_rule.json"))["models"]
    label = {m: m != "yolo11n_seg" for m in MODELS6}
    out = {}
    for m in MODELS6:
        rest = [x for x in MODELS6 if x != m]
        yes = [rule[x]["ratio"] for x in rest if label[x]]; no = [rule[x]["ratio"] for x in rest if not label[x]]
        thr = (max(yes) + min(no)) / 2 if no else 1.0
        dec = rule[m]["ratio"] <= thr
        out[m] = dict(ratio=rule[m]["ratio"], threshold=thr, decision=bool(dec), label=label[m], agrees=bool(dec == label[m]))
    full = (max(rule[x]["ratio"] for x in MODELS6 if label[x]) + rule["yolo11n_seg"]["ratio"]) / 2
    out["_full_rule_threshold"] = full
    out["_new_models"] = {m: dict(ratio=rule[m]["ratio"], yields_at_090=rule[m]["ratio"] <= 0.9, yields_at_full=rule[m]["ratio"] <= full)
                          for m in NEWM}
    return out


if __name__ == "__main__":
    S = {}

    held = json.load(open(f"{R}/heldout_summary_traces_heldout.json"))["rows"]
    heavy = json.load(open(f"{R}/rows_traces_heavy.json")); duty = json.load(open(f"{R}/rows_traces_duty.json"))
    ALL = lambda r: True
    S["kind"] = {"heldout": primary(held, "edgeadart-typed", "edgeadart", ALL),
                 "heldout_lat_h1": primary(held, "edgeadart-typed", "edgeadart", lambda r: r["cond"] == "lat_h1"),
                 "heavy": primary(heavy, "edgeadart-typed", "edgeadart", ALL),
                 "heavy_lat_h3": primary(heavy, "edgeadart-typed", "edgeadart", lambda r: r["cond"] == "lat_h3"),
                 "duty": primary(duty, "edgeadart-typed", "edgeadart", ALL, "ct_thr")}
    S["kind_per_model"] = {"heldout": per_model(held, "edgeadart-typed", "edgeadart", MODELS6),
                           "heavy": per_model(heavy, "edgeadart-typed", "edgeadart", MODELS6)}
    yields = {m: d["yields"] for m, d in json.load(open(f"{R}/y7_rule.json"))["models"].items()}
    TESTS = {


        "yield1": ("traces_yield", [("primary", "announced-yield", "announced", ALL)], ("announced-yield", "edgeadart-typed", ALL),
                   {"yield": "announced-yield", "noyield": "announced"}),
        "yield2": ("traces_yield3", [("H1", "announced2-yield", "announced-yield", ALL), ("H2", "announced2-yield", "announced2", ALL)],
                   ("announced2-yield", "announced2", ALL), {"yield": "announced2-yield", "noyield": "announced2"}),
        "yield3": ("traces_lead", [("H1", "announced2-yield-lead", "announced2-yield", ALL), ("H2", "announced2-yield-lead", "announced2-lead", ALL)],
                   ("announced2-yield-lead", "announced2-lead", ALL), {"yield": "announced2-yield-lead", "noyield": "announced2-lead"}),
        "yield4": ("traces_unseen", [("H1", "announced2-yield-lead", "announced2-lead", lambda r: r["cond"] in PLAIN),
                                     ("H2", "announced2-yield-lead", "announced2-lead", lambda r: r["cond"] in DEPART)],
                   ("announced2-yield-lead", "announced2-lead", ALL), {"yield": "announced2-yield-lead", "noyield": "announced2-lead"}),
        "yield5": ("traces_y7", [("H1", "announced2-yield2-lead", "announced2-lead", lambda r: r["model"] in MODELS6 and yields[r["model"]]),
                                 ("H2", "announced2-yield2-lead", "announced2-lead", lambda r: r["model"] in NEWM and yields[r["model"]])],
                   ("announced2-yield2-lead", "announced2-lead", lambda r: yields[r["model"]]),
                   {"yield": "announced2-yield2-lead", "noyield": "announced2-lead"})}
    S["timeline"] = {}
    for t, (d, hs, crit, arms) in TESTS.items():
        rows, runs = load_dir(d)
        a, b = arms["yield"], arms["noyield"]
        models = sorted({r["model"] for r in runs})
        res = dict(hypotheses={h: primary(rows, x, y, sel) for h, x, y, sel in hs},
                   own_cost=own_cost(runs, crit[0], crit[1], crit[2]),
                   per_load=per_load(rows, arms, models))
        if t != "yield5":
            res["dev_vs_new"] = dict(dev=group(rows, a, b, DEV), deit_seg=group(rows, a, b, ("deit_tiny", "yolo11n_seg")))
        else:
            pm = per_model(rows, a, b, models)
            seg = list(run_means(diffs(rows, b, a, "ct_p99", PERIODIC, lambda r: r["model"] == "yolo11n_seg")).values())
            pm["_seg_refusal"] = dict(reduction_mean=float(np.mean(seg)), reduction_ub95_t=t_ci(seg, True), sesoi=0.05,
                                      equivalent=bool(t_ci(seg, True) < 0.05))
            res["per_model"] = pm
            res["own_cost_all8"] = own_cost(runs, crit[0], crit[1])
        S["timeline"][t] = res
    S["cells"] = cell_tests()
    S["check_loo"] = check_loo()
    json.dump(S, open(f"{R}/review3_exploratory.json", "w"), indent=1, default=float)
    with open(f"{R}/review3_exploratory.txt", "w") as fh:
        def w(*x):
            s = " ".join(map(str, x)); print(s); fh.write(s + "\n")
        P = lambda v: (f"n {v['n']} mean {v['mean']:+.4f} p {v['p']:.2g} | runs {v['runs_lower']}/{v['n_runs']} lower p_run {v['p_run']:.2g} "
                       f"run CI [{v['run_ci'][0]:+.4f},{v['run_ci'][1]:+.4f}] | ICC {v['icc']:.2f} (k {v['k']:.1f}, deff {v['design_effect']:.2f})")
        w("== R10 kind tests"); [w(f"  {k}: {P(v)}") for k, v in S["kind"].items()]
        for ev, pm in S["kind_per_model"].items():
            w(f"== R11 {ev} per model (run means, t 95%)")
            for m, v in pm.items(): w(f"  {m:20s} {v['mean']:+.4f} [{v['t_ci'][0]:+.4f},{v['t_ci'][1]:+.4f}] runs lower {v['runs_lower']}/{v['n_runs']}")
        for t, res in S["timeline"].items():
            w(f"== {t}")
            for h, v in res["hypotheses"].items(): w(f"  R10 {h}: {P(v)}")
            c = res["own_cost"]
            w(f"  R13 own miss {100 * c['mean_a']:.2f}% vs {100 * c['mean_b']:.2f}%: diff {100 * c['diff']:+.2f} pt, one-sided 95% UB "
              f"{100 * c['ub95_boot']:+.2f} (boot) {100 * c['ub95_t']:+.2f} (t), margin 1 pt, n_runs {c['n_runs']}")
            if "own_cost_all8" in res:
                c = res["own_cost_all8"]; w(f"  R13 all eight: diff {100 * c['diff']:+.2f} pt UB {100 * c['ub95_boot']:+.2f} (boot) {100 * c['ub95_t']:+.2f} (t)")
            if "dev_vs_new" in res:
                for g, v in res["dev_vs_new"].items():
                    w(f"  R11 {g}: {v['mean']:+.4f} t [{v['t_ci'][0]:+.4f},{v['t_ci'][1]:+.4f}] runs lower {v['runs_lower']}/{v['n_runs']} p_run {v['p_run']:.2g}")
            if "per_model" in res:
                for m, v in res["per_model"].items():
                    if m.startswith("_"): w(f"  R11 {m}: {v}")
                    else: w(f"  R11 {m:20s} {v['mean']:+.4f} [{v['t_ci'][0]:+.4f},{v['t_ci'][1]:+.4f}] runs lower {v['runs_lower']}/{v['n_runs']}")
            w("  R14 own miss per (model, load) [%] yield / no yield:")
            for m, ls in res["per_load"].items():
                w("   ", f"{m:20s}", "  ".join(f"{L}: {100 * v['yield']:.2f}/{100 * v['noyield']:.2f}" for L, v in ls.items() if v["yield"] is not None))
        for name, res in S["cells"].items():
            w(f"== {name}")
            for k, v in res.items():
                if k == "per_model_load": continue
                w(f"  R13 {k}: {100 * v['mean_a']:.2f}% vs {100 * v['mean_b']:.2f}% diff {100 * v['diff']:+.2f} pt, one-sided 95% UB "
                  f"{100 * v['ub95_cells']:+.2f} (cells) {100 * v['ub95_models']:+.2f} (models)")
            for m, ls in res["per_model_load"].items():
                w("   ", f"{m:20s}", " | ".join(f"{L}: " + " ".join(f"{a} {100 * x:.1f}" for a, x in v.items() if a != "n_cells") for L, v in ls.items()))
        w("== R12 leave-one-model-out"); [w(f"  {k}: {v}") for k, v in S["check_loo"].items()]
