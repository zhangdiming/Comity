import collections, glob, json
import numpy as np
from analyze_yield6 import cells

rows = [json.loads(l) for f in sorted(glob.glob("results/yield6_cells_*.jsonl")) for l in open(f) if l.strip()]
C = cells(rows)
out = {}
for L in (0.35, 0.6, 0.8):
    lim = [r for r in rows if r["arm"] == "aimd" and r["load"] == L]
    keys = sorted({(m, ct) for (m, ct, l, arm) in C if l == L and arm == "yield2"})
    p = {a: [C[(m, ct, L, a)]["ct_p99"] for m, ct in keys] for a in ("yield2", "aimd", "typed")}
    out[str(L)] = dict(runs=len(lim), cells=len(keys),
                       limit_rel_sat_mean=round(float(np.mean([r["aimd_r"] for r in lim])), 3),
                       limit_rel_sat_min=round(float(np.min([r["aimd_r"] for r in lim])), 3),
                       slowed_share=round(float(np.mean([r["aimd_slowed"] for r in lim])), 3),
                       p99_yield2=round(float(np.mean(p["yield2"])), 3), p99_aimd=round(float(np.mean(p["aimd"])), 3),
                       p99_typed=round(float(np.mean(p["typed"])), 3),
                       yield2_lower=int(sum(y < a for y, a in zip(p["yield2"], p["aimd"]))),
                       aimd_lower_than_typed=int(sum(a < t for a, t in zip(p["aimd"], p["typed"]))))
json.dump(out, open("results/ratelimit_exploratory.json", "w"), indent=1)
for L, v in out.items(): print(L, v)
