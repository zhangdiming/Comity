import argparse, collections, glob, gzip, json, os, sys
import numpy as np
from scipy.stats import wilcoxon, t as tdist
from analyze_r4 import phase_rows

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results")
MODELS = ("deit_tiny", "efficientnet_lite0", "mobilenetv3_small", "yolo11n", "yolo11n_seg", "yolov8n")
TARGET, BEST_EFFORT = (1, 3, 5, 6, 8), (2, 7)
LOADS = (0.35, 0.6, 0.8)
EVALS = {

    "heldout": ("traces_fd_heldout", (6, 7, 8, 9, 10), "ct_p99", 1, "charac4", "lat", "traces_heldout", "scenario_heldout.py", "TIMELINE_H"),
    "heavy": ("traces_fd_heavy", (11, 12, 13, 14, 15), "ct_p99", 1, "charac5", "lat", "traces_heavy", "scenario_heavy.py", "TIMELINE_X"),
    "duty": ("traces_fd_duty", (16, 17, 18, 19, 20), "ct_thr", -1, "charac6", "be", "traces_duty", "scenario_duty.py", "TIMELINE_D")}
A, B = "edgeadart-typed", "fixed-design"
RNG = np.random.default_rng(20261122); NBOOT = 10000


def boot(x):
    x = np.asarray(x, float); i = RNG.integers(0, len(x), (NBOOT, len(x)))
    return [float(v) for v in np.percentile(x[i].mean(1), [2.5, 97.5])]


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order): run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run)
    return [float(v) for v in adj]


def rows_of(tdir):
    rows, misses = [], {}
    for f in sorted(glob.glob(os.path.join(HERE, tdir, "*.json.gz"))):
        rs, _ = phase_rows(f); rows += rs
        tr = json.load(gzip.open(f)); m = tr["args"]["model"]
        rt, seed = os.path.basename(f)[len(m) + 1:-8].rsplit("_s", 1)
        recs = [r for r in tr["records"] if r["phase"] >= 0]
        misses[(m, rt, int(seed))] = float(np.mean([r["dropped"] or r["lat"] > tr["slo"] for r in recs]))
    return rows, misses


def run_means(rows, rt, metric, phases):
    by = collections.defaultdict(list)
    for r in rows:
        if r["rt"] == rt and r["phase"] in phases and r.get(metric) is not None: by[(r["model"], r["seed"])].append(r[metric])
    return {k: float(np.mean(v)) for k, v in by.items() if len(v) == len(phases)}


def compare_runs(a, b):
    ks = sorted(set(a) & set(b)); d = np.array([a[k] - b[k] for k in ks])
    if len(ks) < 6: return None
    return dict(n=len(ks), mean_a=float(np.mean([a[k] for k in ks])), mean_b=float(np.mean([b[k] for k in ks])),
                mean_diff=float(d.mean()), ci=boot(d), lower=int((d < 0).sum()), higher=int((d > 0).sum()),
                p=float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0)


def compare_phases(rows, metric, phases):
    key = lambda r: (r["model"], r["seed"], r["phase"])
    X = {key(r): r[metric] for r in rows if r["rt"] == A and r["phase"] in phases and r.get(metric) is not None}
    Y = {key(r): r[metric] for r in rows if r["rt"] == B and r["phase"] in phases and r.get(metric) is not None}
    ks = sorted(set(X) & set(Y)); d = np.array([X[k] - Y[k] for k in ks])
    if len(ks) < 6: return None
    return dict(n=len(ks), mean_diff=float(d.mean()), lower=int((d < 0).sum()), higher=int((d > 0).sum()),
                p=float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0)


def per_model(a, b):
    out = {}
    for m in MODELS:
        d = np.array([a[k] - b[k] for k in sorted(set(a) & set(b)) if k[0] == m])
        if len(d) >= 2:
            h = tdist.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            out[m] = dict(n=len(d), mean_diff=float(d.mean()), t_ci=[float(d.mean() - h), float(d.mean() + h)],
                          lower=int((d < 0).sum()))
    return out


def analyze(smoke=False):
    out, primary = {}, []
    choice = json.load(open(f"{R}/fixed_design_choice.json"))
    out["choice"] = {m: v["choice"] for m, v in choice["models"].items()}
    evals = {"smoke": ("traces_fd_smoke", None, "ct_p99", 1, None, "lat", None, None, None)} if smoke else EVALS
    for ev, (tdir, seeds, metric, sign, _, _, reg, _, _) in evals.items():
        rows, misses = rows_of(tdir)
        if not rows: continue
        ra, rb = run_means(rows, A, metric, TARGET), run_means(rows, B, metric, TARGET)
        res = dict(primary=compare_runs(ra, rb), phases=compare_phases(rows, metric, TARGET), per_model=per_model(ra, rb))
        ma = {(k[0], k[2]): v for k, v in misses.items() if k[1] == A}; mb = {(k[0], k[2]): v for k, v in misses.items() if k[1] == B}
        res["own_miss"] = compare_runs(ma, mb); res["own_miss_per_model"] = per_model(ma, mb)
        if metric == "ct_p99":
            res["best_effort_phases"] = compare_runs(run_means(rows, A, "ct_thr", BEST_EFFORT), run_means(rows, B, "ct_thr", BEST_EFFORT))
            res["neighbour_deadline_miss"] = {rt: float(np.mean([r["ct_miss"] for r in rows if r["rt"] == rt and r.get("ct_miss") is not None]))
                                              for rt in (A, B)}
        if reg and os.path.isdir(os.path.join(HERE, reg)):
            rr, rm = rows_of_registered(reg)
            res["registered_typed"] = dict(metric=float(np.mean(list(run_means(rr, A, metric, TARGET).values()))),
                                           own_miss=float(np.mean([v for k, v in rm.items() if k[1] == A])),
                                           this_session=dict(metric=res["primary"]["mean_a"] if res["primary"] else None,
                                                             own_miss=float(np.mean(list(ma.values()))) if ma else None))
        res["sign"] = sign; out[ev] = res
        if res["primary"]: primary.append((ev, res["primary"]["p"]))
    for (ev, _), p in zip(primary, holm([p for _, p in primary])): out[ev]["primary"]["p_holm"] = p
    return out


def rows_of_registered(reg):
    rows, misses = [], {}
    for f in sorted(glob.glob(os.path.join(HERE, reg, f"*_{A}_s*.json.gz"))):
        rs, _ = phase_rows(f); rows += rs
        tr = json.load(gzip.open(f)); m = tr["args"]["model"]; seed = int(os.path.basename(f)[:-8].rsplit("_s", 1)[1])
        recs = [r for r in tr["records"] if r["phase"] >= 0]
        misses[(m, A, seed)] = float(np.mean([r["dropped"] or r["lat"] > tr["slo"] for r in recs]))
    return rows, misses


def predict():

    import ast
    choice = json.load(open(f"{R}/fixed_design_choice.json"))["models"]
    COND = lambda ph: "".join(f"{k}{ph[k]}" for k in ("cpu", "gpu", "mem") if ph.get(k)) or "nominal"
    out = {}
    for ev, (_, _, metric, sign, extra, kind, _, path, tname) in EVALS.items():
        node = next(n for n in ast.parse(open(os.path.join(HERE, path)).read()).body
                    if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == tname)
        tl = eval(compile(ast.Expression(node.value), path, "eval"), {"dict": dict})
        rows = json.load(open(f"{R}/" + {"heldout": "heldout_summary_traces_heldout.json", "heavy": "rows_traces_heavy.json",
                                          "duty": "rows_traces_duty.json"}[ev]))
        rows = rows["rows"] if isinstance(rows, dict) else rows
        res = {}
        for m in MODELS:
            alone, cells = {}, collections.defaultdict(dict)
            for f in ("charac2", "charac3", extra):
                for l in open(f"{R}/{f}_{m}.jsonl"):
                    r = json.loads(l)
                    if r["cfg"] == "alone": alone[r["cond"]] = r
                    else: cells[(r["cond"], r["load"])][r["cfg"]] = r
            k = choice[m]["choice"]
            pc = [(cond, cells[(cond, min(LOADS, key=lambda x: abs(x - p["load"])))][k]) for p in tl for cond in [p.get(kind) or COND(p)]]
            nb = [(r["ct_p99"] / alone[c]["ct_p99"]) if metric == "ct_p99" else (r["ct_gpu_rate"] / alone[c]["ct_gpu_rate"])
                  for i, (c, r) in enumerate(pc) if i in TARGET]
            meas = [r[metric] for r in rows if r["rt"] == A and r["model"] == m and r["phase"] in TARGET and r.get(metric) is not None]
            mm = [r["miss"] for r in rows if r["rt"] == A and r["model"] == m and r.get("miss") is not None]
            res[m] = dict(choice=k, fixed_cell=float(np.mean(nb)), typed_measured=float(np.mean(meas)) if meas else None,
                          fixed_cell_miss=float(np.mean([r["miss"] for _, r in pc])), typed_measured_miss=float(np.mean(mm)) if mm else None)
        allm = lambda f: float(np.mean([v[f] for v in res.values() if v[f] is not None]))
        out[ev] = dict(per_model=res, fixed_cell=allm("fixed_cell"), typed_measured=allm("typed_measured"),
                       fixed_cell_miss=allm("fixed_cell_miss"), typed_measured_miss=allm("typed_measured_miss"))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--predict", action="store_true"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.predict:
        res = predict()
        for ev, v in res.items():
            print(f"{ev:8s} fixed-design cell estimate {v['fixed_cell']:.3f} | comity-typed registered {v['typed_measured']:.3f} | "
                  f"own miss cells {100 * v['fixed_cell_miss']:.2f}% vs typed measured {100 * v['typed_measured_miss']:.2f}%")
            for m, x in v["per_model"].items():
                print(f"   {m:20s} {x['choice']:14s} {x['fixed_cell']:.3f} vs {x['typed_measured']:.3f}   miss {100 * x['fixed_cell_miss']:.2f}% vs {100 * x['typed_measured_miss']:.2f}%")
        sys.exit(0)
    res = analyze(a.smoke)
    name = "fixeddesign_smoke" if a.smoke else "fixeddesign_summary"
    json.dump(res, open(f"{R}/{name}.json", "w"), indent=1)
    with open(f"{R}/{name}.txt", "w") as fh:
        for ev, v in res.items():
            if ev == "choice": print("choice", v, file=fh); continue
            print(ev, json.dumps({k: v[k] for k in v if k != "per_model"}, indent=None), file=fh)
    print(open(f"{R}/{name}.txt").read())
