import json, sys, glob, collections
import numpy as np

rows = [json.loads(l) for f in sys.argv[1:] or glob.glob("results/charac_*.jsonl") for l in open(f)]
cells = collections.defaultdict(dict)
for r in rows: cells[(r["model"], r["cond"], r["rate"])][r["cfg"]] = r


def key(r):
    return (round(r["miss"], 3), r["p95"] if r["p95"] is not None else 1e9)


print("== best configuration per cell")
best = {}
for c in sorted(cells):
    b = min(cells[c].values(), key=key); best[c] = b
    print(f"{c[0]:18s} {c[1]:9s} {c[2]:5.0f}/s  best {b['cfg']:11s} miss {b['miss']:.3f} p95 {b['p95']:.1f} "
          f"thr {b['thr']:.1f} P {b['power']:.1f}W")

print("\n== fixed-configuration regret (mean extra miss rate / p95 ratio vs per-cell best)")
for model in sorted({c[0] for c in cells}):
    mc = [c for c in cells if c[0] == model]
    cfgs = sorted(set.intersection(*[set(cells[c]) for c in mc]))
    res = []
    for cfg in cfgs:
        dm = [cells[c][cfg]["miss"] - best[c]["miss"] for c in mc]
        pr = [cells[c][cfg]["p95"] / best[c]["p95"] for c in mc if cells[c][cfg]["p95"]]
        nom = [cells[c][cfg]["miss"] for c in mc if c[1] == "nominal"]
        res.append((np.mean(dm), np.mean(pr), max(dm), np.mean(nom), cfg))
    res.sort()
    for dm, pr, mx, nom, cfg in res[:6]:
        print(f"{model:18s} {cfg:11s} mean +miss {dm:.3f} max +miss {mx:.3f} p95x {pr:.2f} nominal-miss {nom:.3f}")

    nominal_best = min(cfgs, key=lambda cfg: (np.mean([cells[c][cfg]["miss"] for c in mc if c[1] == "nominal"]),
                                               np.mean([cells[c][cfg]["p95"] or 1e9 for c in mc if c[1] == "nominal"])))
    dm = [cells[c][nominal_best]["miss"] - best[c]["miss"] for c in mc]
    print(f"{model:18s} nominal-tuned = {nominal_best}: mean +miss {np.mean(dm):.3f}, worst cell +miss {max(dm):.3f}")
