import glob, gzip, json, os, collections
import numpy as np
from analyze_duty import label_of, rows_of, DUTY, R
from analyze_detect import detected
files = sorted(glob.glob(os.path.join(os.path.dirname(R), "traces_duty", "*.json.gz")))
acc = collections.defaultdict(collections.Counter)
for f in files:
    tr = json.load(gzip.open(f)); m = tr["args"]["model"]
    rt = os.path.basename(f)[len(m) + 1:-8].rsplit("_s", 1)[0]
    if rt not in ("edgeadart", "edgeadart-typed"): continue
    starts = [b for p, b in tr["bounds"] if p >= 0]; ends = starts[1:] + [tr["duration"]]; det = detected(tr)
    for ph, (t0, t1) in enumerate(zip(starts, ends)):
        P = tr["phases"][ph]; cond = label_of(P)
        if cond is None: continue
        for t, s in det:
            if t0 <= t < t1:
                part = "first5" if t - t0 < 5.0 else "after5"
                acc[(rt, m, ph, part)][s[1]] += 1
models = sorted({k[1] for k in acc})
for rt in ("edgeadart-typed", "edgeadart"):
    print(rt)
    for part in ("after5", "first5"):
        print(" ", part, "phase: " + " | ".join(f"{ph}" for ph in (1, 2, 3, 5, 6, 8)))
        for m in models:
            cells = []
            for ph in (1, 2, 3, 5, 6, 8):
                n = acc[(rt, m, ph, part)]; tot = sum(n.values())
                cells.append("/".join(f"{n[k] / tot:.2f}" for k in (0, 1, 2)) if tot else "-")
            print(f"    {m:18s} " + " | ".join(cells))
cache = f"{R}/rows_traces_duty.json"
rows = json.load(open(cache)) if os.path.exists(cache) else rows_of(files)
by = collections.defaultdict(dict)
for r in rows:
    if r["phase"] in DUTY and r.get("ct_thr") is not None: by[(r["model"], r["phase"], r["seed"])][r["rt"]] = r["ct_thr"]
print("typed - edgeadart ct_thr, mean over seeds, per model x phase (1 3 5 6 8)")
for m in models:
    print(f"  {m:18s}", " ".join(f"{np.mean([v['edgeadart-typed'] - v['edgeadart'] for (mm, ph, s), v in by.items() if mm == m and ph == p]):+.3f}" for p in DUTY))
print("own miss % per runtime per model (all phases)")
mi = collections.defaultdict(list)
for r in rows: mi[(r["rt"], r["model"])].append(r["miss"])
for rt in ("oracle-polite", "known-kind", "edgeadart-typed", "edgeadart", "async-best"):
    print(f"  {rt:16s}", " ".join(f"{100 * np.mean(mi[(rt, m)]):.2f}" for m in models))
print("own miss % per runtime per phase (pooled)")
mp = collections.defaultdict(list)
for r in rows: mp[(r["rt"], r["phase"])].append(r["miss"])
for rt in ("oracle-polite", "known-kind", "edgeadart-typed", "edgeadart", "async-best"):
    print(f"  {rt:16s}", " ".join(f"{100 * np.mean(mp[(rt, p)]):.2f}" for p in range(10)))
