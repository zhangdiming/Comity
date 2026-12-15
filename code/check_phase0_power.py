import gzip, json, glob, collections, sys, numpy as np
MODELS = sorted(["yolo11n", "yolo11n_seg", "yolov8n", "mobilenetv3_small", "efficientnet_lite0", "deit_tiny"], key=len, reverse=True)
rows = []
for d in sorted(glob.glob("traces_*")):
    for f in glob.glob(d + "/*.json.gz"):
        try: tr = json.load(gzip.open(f))
        except Exception: continue
        b = dict(tr.get("bounds") or [])
        if 0 not in b or 1 not in b: continue
        P0 = tr["phases"][0]
        if any(P0.get(k) for k in ("cpu", "gpu", "mem", "lat", "gpulat", "cpulat")): continue
        p = [s["power_w"] for s in tr["telemetry"] if b[0] <= s["t"] < b[1]]
        if not p: continue
        name = f.split("/")[1]; m = next(x for x in MODELS if name.startswith(x + "_"))
        rows.append((d, name, m, P0["rate"], float(np.mean(p))))
g = collections.defaultdict(list)
for d, f, m, r, p in rows:
    if d != "traces_lead_dev_contaminated": g[(m, r)].append(p)
med = {k: float(np.median(v)) for k, v in g.items()}
print("traces", len(rows), "kept", sum(map(len, g.values())), "groups", len(g))
ex = sorted(((p - med[(m, r)], d, f, round(p, 2), round(med[(m, r)], 2), len(g[(m, r)])) for d, f, m, r, p in rows), reverse=True)
for e in ex[:14]: print([round(e[0], 2), *e[1:]])
kept = [e for e in ex if e[1] != "traces_lead_dev_contaminated"]
print("kept max excess", round(kept[0][0], 2), kept[0][1:3])
for d in ("traces_lead_dev", "traces_lead_dev_contaminated"):
    v = [e for e in ex if e[1] == d]; print(d, "power", min(x[3] for x in v), max(x[3] for x in v), "median", min(x[4] for x in v), max(x[4] for x in v), "n per group", min(x[5] for x in v))
