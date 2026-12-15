import argparse, collections, json
import numpy as np
from scipy.stats import wilcoxon

ARMS = ("typed", "yield2", "nowait", "shift2")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--json", default="results/r21_deadline_exploratory.json")
    a = ap.parse_args()
    d = json.load(open("results/r21a_summary.json"))
    cells = collections.defaultdict(dict)
    for k, v in d["cells"].items():
        m, ct, load, arm = k.split("|"); cells[(m, ct, load)][arm] = v
    assert len(cells) == 48 and all(set(c) == set(ARMS) for c in cells.values())
    out = {"note": "exploratory, not in plan r21_plan_20261126.txt, run after its registered analysis (revision r22)"}

    modes = {}
    for arm in ARMS:
        rs = [c[arm] for c in cells.values() if c[arm].get("submitted")]
        pk, rk = ("nw_predict", "nw_react") if arm == "nowait" else ("predict", "react")
        modes[arm] = dict(yielding=float(np.mean([(r.get(pk, 0) + r.get(rk, 0)) / r["submitted"] for r in rs])),
                          reactive=float(np.mean([r.get(rk, 0) / r["submitted"] for r in rs])),
                          registered_yield_mode_share=d["per_arm"][arm]["yield_mode_share"])
    out["modes"] = modes

    miss = {arm: float(np.mean([c[arm]["ct_miss"] for c in cells.values()])) for arm in ARMS}
    out["ct_miss_mean"] = miss
    tests = {}
    for x, y in (("yield2", "typed"), ("yield2", "nowait"), ("nowait", "typed"), ("yield2", "shift2")):
        dx = np.array([c[x]["ct_miss"] - c[y]["ct_miss"] for c in cells.values()])
        nz = dx[dx != 0]
        tests[f"{x}_vs_{y}"] = dict(lower=int((dx < 0).sum()), higher=int((dx > 0).sum()), ties=int((dx == 0).sum()),
                                    p=float(wilcoxon(nz).pvalue) if len(nz) else None, mean_diff=float(dx.mean()))
    out["ct_miss_tests"] = tests
    per_ct = {}
    for ct in sorted({k[1] for k in cells}):
        per_ct[ct] = {arm: float(np.mean([c[arm]["ct_miss"] for k, c in cells.items() if k[1] == ct])) for arm in ARMS}
    out["ct_miss_per_cotenant"] = per_ct
    print("modes:", json.dumps(modes, indent=0))
    print("ct_miss:", {k: round(100 * v, 3) for k, v in miss.items()})
    for k, t in tests.items(): print(k, t)
    for ct, v in per_ct.items(): print(ct, {k: round(100 * x, 3) for k, x in v.items()})
    json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
