import collections, json, os
import numpy as np
from explore_review3 import load_dir, own_cost, per_model, PERIODIC, MODELS6, NEWM, boot_mean, t_ci

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
rng = np.random.default_rng(20261031)
B = 10000


def cells(f):
    by = collections.defaultdict(dict)
    for k, v in json.load(open(f"{R}/{f}"))["cells"].items():
        m, ct, L, arm = k.split("|"); by[(m, ct, L)][arm] = v
    return by


def cell_scale(by, arms):
    ks = sorted(k for k in by if all(a in by[k] for a in arms))
    out = dict(n_cells=len(ks))
    for a in arms:
        out[a] = dict(ct_p99=float(np.mean([by[k][a]["ct_p99"] for k in ks])), ct_p99_ms=float(np.mean([by[k][a]["ct_p99_ms"] for k in ks])),
                      ct_miss=float(np.mean([by[k][a]["ct_miss"] for k in ks])))
    return out


def cell_models(by, a, b):
    ks = sorted(k for k in by if a in by[k] and b in by[k])
    models = sorted({k[0] for k in ks})
    dm = {m: float(np.mean([by[k][a]["ct_p99"] - by[k][b]["ct_p99"] for k in ks if k[0] == m])) for m in models}
    x = np.array(list(dm.values()))
    ub = float(np.percentile(x[rng.integers(0, len(x), (B, len(x)))].mean(1), 95))
    return dict(per_model=dm, models_lower=int((x < 0).sum()), n_models=len(x), mean=float(x.mean()), ub95_models=ub)


def phase_scale(rows, arm, sel):
    xs = [r for r in rows if r["rt"] == arm and r["phase"] in PERIODIC and sel(r) and r.get("ct_p99_ms") is not None]
    return dict(n=len(xs), ct_p99=float(np.mean([r["ct_p99"] for r in xs])), ct_p99_ms=float(np.mean([r["ct_p99_ms"] for r in xs])),
                ct_miss=float(np.mean([r["ct_miss"] for r in xs])))


if __name__ == "__main__":
    S = {}
    rows, runs = load_dir("traces_lead")
    S["yield3_criterion2"] = own_cost(runs, "announced2-yield-lead", "announced2-yield")
    c1, c2 = cells("yield_cells_summary.json"), cells("yield6_summary.json")
    S["scale_cell1"] = cell_scale(c1, ("typed", "yield"))
    S["scale_cell2"] = cell_scale(c2, ("typed", "yield2", "mps-low", "aimd"))
    S["models_cell1"] = cell_models(c1, "yield", "typed")
    S["models_cell2"] = {a: cell_models(c2, a, "typed") for a in ("yield2", "mps-low", "aimd")}
    S["models_cell2"]["yield2-vs-aimd"] = cell_models(c2, "yield2", "aimd")
    S["models_cell2"]["yield2-vs-mps-low"] = cell_models(c2, "yield2", "mps-low")
    rows5, _ = load_dir("traces_y7")
    yields = {m: d["yields"] for m, d in json.load(open(f"{R}/y7_rule.json"))["models"].items()}
    for h, ms in (("H1", MODELS6), ("H2", NEWM)):
        sel = lambda r, ms=ms: r["model"] in ms and yields[r["model"]]
        S[f"scale_yield5_{h}"] = {arm: phase_scale(rows5, arm, sel) for arm in ("announced2-yield2-lead", "announced2-lead")}
    S["seg_tests1to4"] = {t: per_model(load_dir(d)[0], a, b, ("yolo11n_seg",))["yolo11n_seg"] for t, d, a, b in (
        ("yield1", "traces_yield", "announced-yield", "announced"), ("yield2", "traces_yield3", "announced2-yield", "announced2"),
        ("yield3", "traces_lead", "announced2-yield-lead", "announced2-lead"), ("yield4", "traces_unseen", "announced2-yield-lead", "announced2-lead"))}
    json.dump(S, open(f"{R}/review3b_exploratory.json", "w"), indent=1, default=float)
    with open(f"{R}/review3b_exploratory.txt", "w") as fh:
        c = S["yield3_criterion2"]
        print(f"yield3 criterion 2 (yield-lead minus yield): {c['n_runs']} runs, {100*c['mean_a']:.2f}% vs {100*c['mean_b']:.2f}%, "
              f"diff {100*c['diff']:+.2f} pts, UB95 boot {100*c['ub95_boot']:+.2f}, t {100*c['ub95_t']:+.2f}", file=fh)
        for k in ("scale_cell1", "scale_cell2", "scale_yield5_H1", "scale_yield5_H2"):
            print(k, {a: (f"{v['ct_p99']:.3f}x {v['ct_p99_ms']:.2f}ms miss {100*v['ct_miss']:.2f}%" if isinstance(v, dict) else v)
                      for a, v in S[k].items()}, file=fh)
        for k in ("models_cell1",):
            v = S[k]; print(k, f"lower in {v['models_lower']}/{v['n_models']} models, mean {v['mean']:+.3f}, UB95 {v['ub95_models']:+.3f}", file=fh)
        for a, v in S["models_cell2"].items():
            print("models_cell2", a, f"lower in {v['models_lower']}/{v['n_models']} models, mean {v['mean']:+.3f}, UB95 {v['ub95_models']:+.3f}", file=fh)
        for k, v in S["seg_tests1to4"].items():
            print("seg", k, f"{v['n_runs']} runs, mean {v['mean']:+.3f}, t95 {v['t_ci'][0]:+.3f} {v['t_ci'][1]:+.3f}, lower in {v['runs_lower']}", file=fh)
    print(open(f"{R}/review3b_exploratory.txt").read())
