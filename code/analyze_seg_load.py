import collections, glob, json, os
import numpy as np
from analyze_r4 import phase_rows
C = os.path.dirname(os.path.abspath(__file__))
T = {"test1": ("traces_yield", "announced-yield", "announced"), "test2": ("traces_yield3", "announced2-yield", "announced2"),
     "test3": ("traces_lead", "announced2-yield-lead", "announced2-lead"), "test4": ("traces_unseen", "announced2-yield-lead", "announced2-lead")}
LOAD = {1: 0.6, 3: 0.35, 5: 0.8, 6: 0.6, 8: 0.6}
out = {}
for t, (d, Y, N) in T.items():
    rows = {}
    for rt in (Y, N):
        for f in glob.glob(os.path.join(C, d, f"yolo11n_seg_{rt}_s*.json.gz")):
            for r in phase_rows(f)[0]:
                if r.get("ct_p99") is not None: rows[(rt, r["seed"], r["phase"])] = r["ct_p99"]
    by = collections.defaultdict(list)
    for (rt, s, ph), v in rows.items():
        if rt == Y and (N, s, ph) in rows: by[LOAD[ph]].append(v - rows[(N, s, ph)])
    out[t] = {str(k): dict(n=len(v), mean_diff=float(np.mean(v)), higher=int(sum(x > 0 for x in v))) for k, v in sorted(by.items())}
    print(t, out[t])
json.dump(out, open(os.path.join(C, "results", "seg_load_exploratory.json"), "w"), indent=1)
