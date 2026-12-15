import collections, json, os
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
rng = np.random.default_rng(20261031)
B = 10000


def summary(x, groups):
    x = np.asarray(x, float); n = len(x)
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    boot = x[rng.integers(0, n, (B, n))].mean(1)
    keys = sorted(set(groups)); idx = {k: np.flatnonzero(np.array(groups) == k) for k in keys}
    cl = [np.concatenate([idx[keys[j]] for j in rng.integers(0, len(keys), len(keys))]) for _ in range(B)]
    cboot = np.array([x[c].mean() for c in cl])
    return dict(n=n, mean=float(x.mean()), t_ci=[float(x.mean() - h), float(x.mean() + h)],
                boot_ci=[float(v) for v in np.percentile(boot, (2.5, 97.5))],
                model_cluster_ci=[float(v) for v in np.percentile(cboot, (2.5, 97.5))],
                lower=int((x < 0).sum()), higher=int((x > 0).sum()))


if __name__ == "__main__":
    by = collections.defaultdict(dict)
    for k, v in json.load(open(f"{R}/yield6_summary.json"))["cells"].items():
        m, ct, L, arm = k.split("|"); by[(m, ct, L)][arm] = v
    keys = sorted(k for k, a in by.items() if "yield2" in a and "mps-low" in a)
    models = [k[0] for k in keys]
    S = dict(mps=dict(
        ct_p99=summary([by[k]["yield2"]["ct_p99"] - by[k]["mps-low"]["ct_p99"] for k in keys], models),
        ct_p99_ms=summary([by[k]["yield2"]["ct_p99_ms"] - by[k]["mps-low"]["ct_p99_ms"] for k in keys], models),
        own_miss_points=summary([100 * (by[k]["yield2"]["miss"] - by[k]["mps-low"]["miss"]) for k in keys], models),
        means=dict(yield2=float(np.mean([by[k]["yield2"]["ct_p99"] for k in keys])),
                   mps_low=float(np.mean([by[k]["mps-low"]["ct_p99"] for k in keys])))))
    json.dump(S, open(f"{R}/review4_exploratory.json", "w"), indent=1)
    with open(f"{R}/review4_exploratory.txt", "w") as fh:
        for k, v in S["mps"].items():
            print("mps", k, v, file=fh)
    print(open(f"{R}/review4_exploratory.txt").read())
