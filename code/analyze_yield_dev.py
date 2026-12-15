import json, sys
from collections import defaultdict
import numpy as np

rows = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
alone = {r["model"]: r for r in rows if r["cfg"] == "alone"}
g = defaultdict(list)
for r in rows:
    if r["cfg"] != "alone": g[(r["model"], r["load"], r["placement"], r["yield"] or "off")].append(r)
print(f"{'model':18s} {'load':>4s} {'setting':14s} {'ct_p99/alone':>12s} {'ct_miss':>7s} {'miss':>6s} {'p99':>6s} "
      f"{'gated':>6s} {'forced':>6s} {'G ms':>5s} {'pred':>5s} {'react':>5s} {'off':>5s}")
for (m, L, p, y), rs in sorted(g.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] != "gpud", kv[0][3] != "off", kv[0][3])):
    f = lambda k: np.mean([r[k] for r in rs if r.get(k) is not None]) if any(r.get(k) is not None for r in rs) else float("nan")
    print(f"{m:18s} {L:4.2f} {p + ' ' + y:14s} {f('ct_p99') / alone[m]['ct_p99']:12.2f} {f('ct_miss'):7.3f} "
          f"{f('miss'):6.3f} {f('p99'):6.1f} {f('gated'):6.0f} {f('forced'):6.0f} {f('G_ms'):5.2f} {f('predict'):5.0f} {f('react'):5.0f} {f('off'):5.0f}")
