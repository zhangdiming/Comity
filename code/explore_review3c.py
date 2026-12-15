import glob, json, os
import numpy as np
from scipy import stats
from explore_review3 import load_dir, per_model, PERIODIC
from analyze_heldout import steady_rows
import analyze_stats

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
MODELS6 = ("deit_tiny", "efficientnet_lite0", "mobilenetv3_small", "yolo11n", "yolo11n_seg", "yolov8n")


def bonferroni(pm, m):
    out = {}
    for x, v in pm.items():
        lo, hi = v["t_ci"]; n = v["n_runs"]; se = (hi - lo) / 2 / stats.t.ppf(0.975, n - 1)
        h = stats.t.ppf(1 - 0.025 / m, n - 1) * se
        out[x] = dict(mean=v["mean"], t_ci=v["t_ci"], bonf_ci=[v["mean"] - h, v["mean"] + h],
                      excl_unadj=bool(lo > 0 or hi < 0), excl_bonf=bool(v["mean"] - h > 0 or v["mean"] + h < 0))
    return dict(m=m, models=out)


if __name__ == "__main__":
    S = {}
    duty = json.load(open(f"{R}/rows_traces_duty.json"))
    S["duty_per_model"] = per_model(duty, "edgeadart-typed", "edgeadart", MODELS6, "ct_thr")
    steady = steady_rows(sorted(glob.glob(f"{HERE}/traces_yield/*.json.gz")))
    S["yield1_steady"] = per_model(steady, "announced-yield", "announced", ("deit_tiny", "yolo11n_seg"))
    rows1, _ = load_dir("traces_yield")
    S["yield1_all"] = per_model(rows1, "announced-yield", "announced", ("deit_tiny", "yolo11n_seg"))
    r3 = json.load(open(f"{R}/review3_exploratory.json"))
    y5 = {x: v for x, v in r3["timeline"]["yield5"]["per_model"].items() if x != "yolo11n_seg" and not x.startswith("_")}
    S["bonferroni"] = dict(heldout=bonferroni(r3["kind_per_model"]["heldout"], 6), heavy=bonferroni(r3["kind_per_model"]["heavy"], 6),
                           yield5=bonferroni(y5, len(y5)))
    main = json.load(open(f"{R}/r4_summary_traces_r4.json"))["rows"]
    lg = lambda r: r["cond"] == "lat_gpu"
    S["main_lat_gpu"] = {b: analyze_stats.test(main, a, "oracle-polite", "ct_p99", None, lg) for a, b in
                         (("edgeadart", "comity"), ("oracle-greedy", "oracle-greedy"))}
    S["main_lat_gpu"]["means"] = {rt: float(np.mean([r["ct_p99"] for r in main if r["rt"] == rt and lg(r) and r.get("ct_p99") is not None]))
                                  for rt in ("edgeadart", "oracle-polite", "oracle-greedy")}
    json.dump(S, open(f"{R}/review3c_exploratory.json", "w"), indent=1, default=float)
    with open(f"{R}/review3c_exploratory.txt", "w") as fh:
        for k in ("duty_per_model", "yield1_steady", "yield1_all"):
            for x, v in S[k].items():
                print(k, x, f"{v['n_runs']} runs, mean {v['mean']:+.4f}, t95 {v['t_ci'][0]:+.4f} {v['t_ci'][1]:+.4f}, lower in {v['runs_lower']}", file=fh)
        for ev, b in S["bonferroni"].items():
            for x, v in b["models"].items():
                print("bonferroni", ev, f"m={b['m']}", x, f"mean {v['mean']:+.3f} t95 {v['t_ci'][0]:+.3f} {v['t_ci'][1]:+.3f} "
                      f"bonf {v['bonf_ci'][0]:+.3f} {v['bonf_ci'][1]:+.3f} excl unadj {v['excl_unadj']} bonf {v['excl_bonf']}", file=fh)
        for k, v in S["main_lat_gpu"].items(): print("main_lat_gpu", k, v, file=fh)
    print(open(f"{R}/review3c_exploratory.txt").read())
