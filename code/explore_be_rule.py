import collections, json, os

MODELS = ("deit_tiny", "efficientnet_lite0", "mobilenetv3_small", "yolo11n", "yolo11n_seg", "yolov8n")
LOADS, TOL, MAX_DEPTH, COND = (0.35, 0.6, 0.8), 0.005, 6, "gpu1"


def charac2(model):
    rows = [json.loads(l) for f in (f"results/charac2_{model}.jsonl", f"results/charac3_{model}.jsonl")
            if os.path.exists(f) for l in open(f)]
    alone = {r["cond"]: r for r in rows if r["cfg"] == "alone"}
    cells = collections.defaultdict(dict)
    for r in rows:
        if r["cfg"] != "alone": cells[(r["cond"], r["load"])][r["cfg"]] = r
    return alone, cells


def rel_thr(r, alone):
    return r["ct_gpu_rate"] / alone[COND]["ct_gpu_rate"]


def rule_choice(cells, L):
    cell = cells[(COND, L)]
    up = cells.get((COND, next((x for x in LOADS if x > L), L)), cell)
    head = lambda r: round(up[r["cfg"]]["miss"], 3) if r["cfg"] in up else 1.0
    best = min(r["miss"] for r in cell.values())
    ok = [r for r in cell.values() if r["miss"] <= best + TOL]
    deep = [r for r in ok if r["depth"] == MAX_DEPTH] or ok
    return min(deep, key=lambda r: (r["workers"], head(r), r["p95"] or 1e9)), ok


out = []
for m in MODELS:
    alone, cells = charac2(m)
    for L in LOADS:
        ch, ok = rule_choice(cells, L)
        top = max(ok, key=lambda r: (rel_thr(r, alone), -r["workers"], -r["depth"]))
        out.append(dict(model=m, load=L, rule=ch["cfg"], rule_thr=round(rel_thr(ch, alone), 4), rule_miss=ch["miss"],
                        best=top["cfg"], best_thr=round(rel_thr(top, alone), 4), best_miss=top["miss"],
                        gap_pt=round(100 * (rel_thr(top, alone) - rel_thr(ch, alone)), 2)))
gaps = [o["gap_pt"] for o in out]
summary = dict(cells=len(out), gap_over_1pt=sum(g > 1 for g in gaps), gap_zero=sum(g == 0 for g in gaps),
               gap_mean_pt=round(sum(gaps) / len(gaps), 2), gap_max_pt=max(gaps), rows=out)
json.dump(summary, open("results/be_rule_exploratory.json", "w"), indent=1)
for o in out:
    print(f"{o['model']:20s} {o['load']:.2f}  rule {o['rule']:12s} {o['rule_thr']:.4f}  best {o['best']:12s} "
          f"{o['best_thr']:.4f}  gap {o['gap_pt']:+.2f} pt")
print({k: v for k, v in summary.items() if k != "rows"})
