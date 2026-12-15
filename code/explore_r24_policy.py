import json, os
import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results")
BUDGET = 2.0


def main():
    cells = json.load(open(os.path.join(R, "r24_summary.json")))["c1"]["cells"]
    admit = {m: v["yields"] for m, v in json.load(open(os.path.join(R, "y7_rule.json")))["models"].items()}
    pol = {"typed (no yielding)": lambda c: "typed", "nowait (no waits)": lambda c: "nowait",
           "yield2 for all": lambda c: "yield2", "yield3 for all (registered arm)": lambda c: "yield3",
           "check + yield2": lambda c: "yield2" if admit[c["model"]] else "typed",
           "check + yield3": lambda c: "yield3" if admit[c["model"]] else "typed", "mps-low": lambda c: "mps-low"}
    val = lambda name, q: np.array([c[pol[name](c)][q] for c in cells])
    out = dict(n_cells=len(cells), refused=sorted(m for m in {c["model"] for c in cells} if not admit[m]),
               policies={}, paired={}, per_model={})
    for name in pol:
        out["policies"][name] = dict(late=float(val(name, "dmiss15").mean()), miss=float(val(name, "miss").mean()),
                                     r99=float(val(name, "r99").mean()),
                                     within_budget=int((val(name, "miss") <= BUDGET).sum()))
    for a, b in (("check + yield3", "typed (no yielding)"), ("check + yield3", "yield3 for all (registered arm)"),
                 ("check + yield3", "mps-low")):
        for q in ("dmiss15", "miss"):
            d = val(a, q) - val(b, q); nz = d[d != 0]
            out["paired"][f"{a} - {b}: {q}"] = dict(mean=float(d.mean()), lower=int((d < 0).sum()),
                                                     higher=int((d > 0).sum()),
                                                     p_two_sided=float(wilcoxon(nz).pvalue) if len(nz) else None)
    for m in sorted({c["model"] for c in cells}):
        cs = [c for c in cells if c["model"] == m]
        out["per_model"][m] = dict(admitted=admit[m], cells=len(cs),
                                   late_yield3_minus_typed=float(np.mean([c["yield3"]["dmiss15"] - c["typed"]["dmiss15"] for c in cs])),
                                   late_yield2_minus_typed=float(np.mean([c["yield2"]["dmiss15"] - c["typed"]["dmiss15"] for c in cs])),
                                   miss_yield3_minus_typed=float(np.mean([c["yield3"]["miss"] - c["typed"]["miss"] for c in cs])),
                                   r99_yield2_over_typed=float(np.mean([c["yield2"]["r99"] / c["typed"]["r99"] for c in cs])))
    json.dump(out, open(os.path.join(R, "r24_policy_exploratory.json"), "w"), indent=1)
    for k, v in out["policies"].items():
        print(f"{k:34s} late {v['late']:6.2f}  miss {v['miss']:5.3f}  r99 {v['r99']:5.3f}  within {v['within_budget']}/{len(cells)}")
    for k, v in out["paired"].items():
        print(f"{k:60s} {v['mean']:+7.3f}  lower {v['lower']:2d} higher {v['higher']:2d}  p {v['p_two_sided']:.2g}")
    for k, v in out["per_model"].items():
        print(f"{k:20s} admitted {v['admitted']!s:5s} late y3-t {v['late_yield3_minus_typed']:+6.2f} y2-t {v['late_yield2_minus_typed']:+6.2f}"
              f"  miss y3-t {v['miss_yield3_minus_typed']:+5.2f}  r99 y2/t {v['r99_yield2_over_typed']:.3f}")


if __name__ == "__main__":
    main()
