import glob, json, os
from multiprocessing import Pool
from analyze_r4 import phase_rows
from analyze_stats import test
from analyze_yield3 import PERIODIC

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
PLAIN, DEPART = ("lat_fast", "lat_vit", "lat_slow"), ("lat_jit", "lat_pair")
ALL = lambda r: True


def rows_of(d):
    with Pool(8) as pool:
        return [r for rs in pool.map(lambda_rows, sorted(glob.glob(f"{HERE}/{d}/*.json.gz"))) for r in rs]


def lambda_rows(f):
    return phase_rows(f)[0]


if __name__ == "__main__":
    yields = {m: d["yields"] for m, d in json.load(open(f"{R}/y7_rule.json"))["models"].items()}
    ORIG = ("yolo11n", "mobilenetv3_small", "efficientnet_lite0", "yolov8n", "yolo11n_seg", "deit_tiny")
    TESTS = {
        "yield1": ("traces_yield", [("primary", "announced-yield", "announced", ALL)]),
        "yield2": ("traces_yield3", [("H1", "announced2-yield", "announced-yield", ALL), ("H2", "announced2-yield", "announced2", ALL)]),
        "yield3": ("traces_lead", [("H1", "announced2-yield-lead", "announced2-yield", ALL), ("H2", "announced2-yield-lead", "announced2-lead", ALL)]),
        "yield4": ("traces_unseen", [("H1", "announced2-yield-lead", "announced2-lead", lambda r: r["cond"] in PLAIN),
                                     ("H2", "announced2-yield-lead", "announced2-lead", lambda r: r["cond"] in DEPART)]),
        "yield5": ("traces_y7", [("H1", "announced2-yield2-lead", "announced2-lead", lambda r: r["model"] in ORIG and yields[r["model"]]),
                                 ("H2", "announced2-yield2-lead", "announced2-lead", lambda r: r["model"] not in ORIG and yields[r["model"]])])}
    out = {}
    for t, (d, hs) in TESTS.items():
        rows = rows_of(d)
        out[t] = {h: test(rows, a, b, "ct_p99", PERIODIC, sel) for h, a, b, sel in hs}
        for h, v in out[t].items():
            print(t, h, f"phase n {v['n']} mean {v['mean']:+.4f} p {v['p']:.2g} | runs {v['runs_lower']}/{v['n_runs']} lower, p_run {v['p_run']:.2g}", flush=True)
    json.dump(out, open(f"{R}/runlevel_yield_exploratory.json", "w"), indent=1, default=float)
