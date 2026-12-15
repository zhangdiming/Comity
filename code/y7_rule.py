import collections, json, os, sys, time
import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
RATIO, MISS = 0.90, 0.01
OUT = f"{R}/y7_rule.json"


def cells(model):
    f = f"{R}/yield6_cells_{model}.jsonl"
    if not os.path.exists(f): f = f"{R}/y7_calib_{model}.jsonl"
    by = collections.defaultdict(list)
    for l in open(f):
        r = json.loads(l)
        if r.get("mps") or r["arm"] not in ("typed", "yield2"): continue
        by[(r["cotenant"], r["load"], r["arm"])].append(r)
    return os.path.basename(f), by


def decide(model):
    src, by = cells(model)
    keys = sorted({(c, L) for c, L, a in by if a == "typed"} & {(c, L) for c, L, a in by if a == "yield2"})
    m = lambda c, L, a, q: float(np.mean([r[q] for r in by[(c, L, a)]]))
    ratio = [m(c, L, "yield2", "ct_p99") / m(c, L, "typed", "ct_p99") for c, L in keys if L < 0.8]
    miss = {a: float(np.mean([m(c, L, a, "miss") for c, L in keys])) for a in ("typed", "yield2")}
    rr = float(np.mean(ratio))
    return dict(source=src, n_cells=len(keys), n_ratio_cells=len(ratio), reps=sorted({len(by[(c, L, a)]) for c, L, a in by}),
                ratio=rr, miss_typed=miss["typed"], miss_yield2=miss["yield2"],
                yields=bool(rr <= RATIO and miss["yield2"] <= miss["typed"] + MISS))


if __name__ == "__main__":
    if os.path.exists(OUT): raise SystemExit(f"{OUT} exists; the decision is made once")
    out = dict(RATIO=RATIO, MISS=MISS, written=time.strftime("%F %T %Z"), models={m: decide(m) for m in sys.argv[1:]})
    json.dump(out, open(OUT, "w"), indent=1)
    for m, d in out["models"].items():
        print(f"{m:20s} {d['source']:34s} cells {d['n_cells']} ratio {d['ratio']:.3f} miss typed {d['miss_typed']:.4f} "
              f"yield2 {d['miss_yield2']:.4f} -> {'yield' if d['yields'] else 'no yield'}")
