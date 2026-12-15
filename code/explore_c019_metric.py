import collections, json, os
R = "results"
MODELS = ["mobilenetv3_small", "efficientnet_lite0", "deit_tiny", "yolov8n", "yolo11n", "yolo11n_seg"]
SRCS = [("lat_gpu", ("charac2", "charac3")), ("lat_h1", ("charac4",)), ("lat_h2", ("charac4",)),
        ("lat_h3", ("charac5",)), ("lat_h4", ("charac5",))]
STATS = ("ct_p99", "ct_p95", "ct_p50", "ct_mean")


def load(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


out = {}
for cond, files in SRCS:
    for m in MODELS:
        rows = sum((load(f"{R}/{f}_{m}.jsonl") for f in files), [])
        cells = collections.defaultdict(list)
        for r in rows:
            if r["cfg"] != "alone" and r["cond"] == cond: cells[r["load"]].append(r)
        for L, rs in sorted(cells.items()):
            best = min(r["miss"] for r in rs); ok = [r for r in rs if r["miss"] <= best + 0.005 and r["miss"] <= 0.02]
            v = {}
            for st in STATS:
                for p in ("gpur", "gpud"):
                    xs = [r[st] for r in ok if r["cfg"].startswith(p + "-") and r.get(st) is not None]
                    v[(st, p)] = min(xs) if xs else None
            out[(cond, m, L)] = v

summary = {}
for cond, _ in SRCS:
    for st in STATS:
        n = gd = gr = tie = 0
        for (c, m, L), v in out.items():
            if c != cond or v[(st, "gpur")] is None or v[(st, "gpud")] is None: continue
            n += 1; rel = v[(st, "gpur")] / v[(st, "gpud")] - 1
            if rel > 0.01: gd += 1
            elif rel < -0.01: gr += 1
            else: tie += 1
        summary[f"{cond}/{st}"] = dict(cells=n, gpud_lower=gd, gpur_lower=gr, within_1pct=tie)
        print(f"{cond:8s} {st:8s} cells {n:2d}  gpud lower {gd:2d}  gpur lower {gr:2d}  within 1% {tie:2d}")

flips = []
for (c, m, L), v in out.items():
    a, b = v[("ct_p99", "gpur")], v[("ct_p99", "gpud")]; x, y = v[("ct_mean", "gpur")], v[("ct_mean", "gpud")]
    if None in (a, b, x, y): continue
    s99 = (a / b - 1 > 0.01) - (a / b - 1 < -0.01); smean = (x / y - 1 > 0.01) - (x / y - 1 < -0.01)
    if s99 != smean: flips.append(dict(cond=c, model=m, load=L, p99_rel=round(a / b - 1, 4), mean_rel=round(x / y - 1, 4)))
print("cells whose p99 and mean verdicts differ:", len(flips))
for f in flips: print("  ", f)
json.dump(dict(note="exploratory, review C019", summary=summary, flips=flips), open(f"{R}/explore_c019_metric.json", "w"), indent=1)
