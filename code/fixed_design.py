import collections, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
OUT = os.path.join(R, "fixed_design_choice.json")
MODELS = ("deit_tiny", "efficientnet_lite0", "mobilenetv3_small", "yolo11n", "yolo11n_seg", "yolov8n")
CONDS = ("nominal", "cpu4", "gpu1", "cpu4gpu1", "lat_gpu")
NEIGHBOUR = ("cpu4", "gpu1", "cpu4gpu1", "lat_gpu")
LOADS = (0.35, 0.6, 0.8)
BUDGET, TOL = 0.02, 0.005


def design_cells(model):

    alone, cells = {}, collections.defaultdict(dict)
    for f in (f"{R}/charac2_{model}.jsonl", f"{R}/charac3_{model}.jsonl"):
        for l in open(f):
            r = json.loads(l)
            if r["cfg"] == "alone": alone[r["cond"]] = r
            else: cells[(r["cond"], r["load"])][r["cfg"]] = r
    return alone, cells


def ct_score(r, alone, cond):

    if cond.startswith("lat"): return -r["ct_p99"] if r.get("ct_p99") is not None else -1e9
    xs = [r[f"ct_{k}_rate"] / alone[cond][f"ct_{k}_rate"] for k in ("cpu", "gpu") if alone.get(cond, {}).get(f"ct_{k}_rate")]
    return float(np.mean(xs)) if xs else -(r["power_w"] or 0) / max(r["thr"], 1e-6)


def parts(cfg):
    p, w, d = cfg.split("-"); return p, int(w[1:]), int(d[1:])


def decide(model):
    alone, cells = design_cells(model)
    keys = [(c, L) for c in CONDS for L in LOADS]
    common = sorted(set.intersection(*[set(cells[k]) for k in keys]))
    best = {k: min(r["miss"] for r in cells[k].values()) for k in keys}
    target = {k: BUDGET if best[k] <= BUDGET else best[k] + TOL for k in keys}
    n_met = {x: sum(cells[k][x]["miss"] <= target[k] for k in keys) for x in common}
    top = max(n_met.values()); kept = [x for x in common if n_met[x] == top]
    ranks = collections.defaultdict(list)
    for k in keys:
        if k[0] not in NEIGHBOUR: continue
        order = sorted(kept, key=lambda x: -ct_score(cells[k][x], alone, k[0]))
        for i, x in enumerate(order): ranks[x].append(i)
    choice = min(kept, key=lambda x: (np.mean(ranks[x]), parts(x)[1], -parts(x)[2]))
    return dict(choice=choice, cells_met=top, n_cells=len(keys), kept=kept,
                mean_rank={x: float(np.mean(ranks[x])) for x in kept},
                unmet=[f"{c}@{L}" for c, L in keys if cells[(c, L)][choice]["miss"] > target[(c, L)]],
                mean_miss=float(np.mean([cells[k][choice]["miss"] for k in keys])))


if __name__ == "__main__":
    if os.path.exists(OUT): raise SystemExit(f"{OUT} exists; the choice is made once")
    models = sys.argv[1:] or MODELS
    out = dict(BUDGET=BUDGET, TOL=TOL, written=time.strftime("%F %T %Z"), models={m: decide(m) for m in models})
    json.dump(out, open(OUT, "w"), indent=1)
    for m, d in out["models"].items():
        print(f"{m:20s} {d['choice']:14s} meets {d['cells_met']}/{d['n_cells']} cells, kept {len(d['kept'])}, "
              f"unmet {d['unmet']}, mean design miss {100 * d['mean_miss']:.2f}%")
