import collections, glob, json, os
import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

if __name__ == "__main__":
    rows = [json.loads(l) for f in sorted(glob.glob(f"{R}/y6dev_cells_*.jsonl")) for l in open(f)]
    alone = {r["model"]: r["ct_p99"] for r in rows if r["arm"] == "alone"}
    cell = collections.defaultdict(list)
    for r in rows:
        if r["load"] is not None: cell[(r["arm"], r["model"], r["load"])].append(r)
    arms = sorted({k[0] for k in cell})
    per = {}
    for a in arms:
        cs = [v for k, v in cell.items() if k[0] == a]
        per[a] = dict(cells=len(cs), ct_p99=float(np.mean([np.mean([r["ct_p99"] for r in v]) / alone[v[0]["model"]] for v in cs])),
                      ct_p99_ms=float(np.mean([np.mean([r["ct_p99"] for r in v]) for v in cs])),
                      miss=float(np.mean([np.mean([r["miss"] for r in v]) for v in cs])),
                      aimd_r=(float(np.mean([r["aimd_r"] for v in cs for r in v if r.get("aimd_r") is not None]))
                              if any(r.get("aimd_r") is not None for v in cs for r in v) else None))
    grid = [a for a in arms if a.startswith("aimd@")]
    ok = [a for a in grid if per[a]["miss"] <= per["typed"]["miss"] + 0.01]
    kappa = lambda a: float(a.split(":")[1])
    if ok:
        best = min(per[a]["ct_p99"] for a in ok)
        tied = [a for a in ok if per[a]["ct_p99"] <= best + 0.01]
        choice = max(tied, key=kappa)
    else:
        choice = min(grid, key=lambda a: per[a]["miss"])
    out = dict(per_arm=per, qualifying=ok, choice=choice)
    json.dump(out, open(f"{R}/y6dev_summary.json", "w"), indent=1)
    for a in arms: print(f"{a:16s}", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in per[a].items()})
    print("qualifying", ok, "-> choice", choice)
