import ast, collections, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
LOADS = (0.35, 0.6, 0.8)
COND = lambda ph: "".join(f"{k}{ph[k]}" for k in ("cpu", "gpu", "mem") if ph.get(k)) or "nominal"
MODELS = ("deit_tiny", "efficientnet_lite0", "mobilenetv3_small", "yolo11n", "yolo11n_seg", "yolov8n")
TARGET = (1, 3, 5, 6, 8)
EVALS = {
    "heldout": ("scenario_heldout.py", "TIMELINE_H", "charac4", "lat", "heldout_summary_traces_heldout.json"),
    "heavy": ("scenario_heavy.py", "TIMELINE_X", "charac5", "lat", "rows_traces_heavy.json"),
    "duty": ("scenario_duty.py", "TIMELINE_D", "charac6", "be", "rows_traces_duty.json")}
BOUNDS = (0.02, 0.005)


def timeline(path, name):
    node = next(n for n in ast.parse(open(os.path.join(HERE, path)).read()).body
                if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == name)
    return eval(compile(ast.Expression(node.value), path, "eval"), {"dict": dict})


def cells(model, extra):
    alone, c = {}, collections.defaultdict(dict)
    for f in ("charac2", "charac3", extra):
        p = f"{R}/{f}_{model}.jsonl"
        if not os.path.exists(p): continue
        for l in open(p):
            r = json.loads(l)
            if r["cfg"] == "alone": alone[r["cond"]] = r
            else: c[(r["cond"], r["load"])][r["cfg"]] = r
    return alone, c


def nb(r, alone, cond):

    if cond.startswith("lat"): return r["ct_p99"] / alone[cond]["ct_p99"] if r.get("ct_p99") else None
    return r["ct_gpu_rate"] / alone[cond]["ct_gpu_rate"] if r.get("ct_gpu_rate") else None


def measured(rows, rt, model, m, phases=None):
    xs = [r[m] for r in rows if r["rt"] == rt and r["model"] == model and r.get(m) is not None
          and (phases is None or r["phase"] in phases)]
    return float(np.mean(xs)) if xs else None


if __name__ == "__main__":
    out = {}
    for ev, (path, tname, extra, kind, mfile) in EVALS.items():
        tl = timeline(path, tname); rows = json.load(open(f"{R}/{mfile}")); rows = rows["rows"] if isinstance(rows, dict) else rows
        metric = "ct_p99" if kind == "lat" else "ct_thr"; sign = 1 if kind == "lat" else -1
        res = {}
        for m in MODELS:
            alone, c = cells(m, extra)
            pc = [(cond, c[(cond, min(LOADS, key=lambda x: abs(x - p["load"])))]) for p in tl for cond in [p.get(kind) or COND(p)]]
            common = set.intersection(*[set(x) for _, x in pc])
            score = {}
            for k in common:
                v = [nb(pc[i][1][k], alone, pc[i][0]) for i in TARGET]
                if None in v: continue
                score[k] = dict(nb=float(np.mean(v)), miss=float(np.mean([x[k]["miss"] for _, x in pc])))
            ab = min(common, key=lambda k: (np.mean([x[k]["miss"] for _, x in pc]), np.mean([x[k]["p95"] or 1e9 for _, x in pc])))

            other = [i for i, p in enumerate(tl) if p.get("gpu") and i not in TARGET]
            if kind == "lat":
                for k in score:
                    xs = [nb(pc[i][1][k], alone, pc[i][0]) for i in other]
                    score[k]["be_thr"] = float(np.mean(xs)) if xs and None not in xs else None
            r = dict(async_best=dict(cfg=ab, **score.get(ab, {})))
            for b in BOUNDS:
                ok = [k for k in score if score[k]["miss"] <= b]
                k = min(ok, key=lambda k: (sign * score[k]["nb"], score[k]["miss"])) if ok else ab
                r[f"fixed_polite_{b}"] = dict(cfg=k, within=bool(ok), **score[k])
            r["measured"] = {rt: dict(nb=measured(rows, rt, m, metric, TARGET), miss=measured(rows, rt, m, "miss"),
                                      be_thr=measured(rows, rt, m, "ct_thr", (2, 7)) if kind == "lat" else None)
                             for rt in ("async-best", "edgeadart-typed", "edgeadart", "oracle-polite", "known-kind")}
            res[m] = r
        pool = lambda f: float(np.mean([f(res[m]) for m in MODELS])) if all(f(res[m]) is not None for m in MODELS) else None
        summ = dict(async_best_cells=dict(nb=pool(lambda r: r["async_best"]["nb"]), miss=pool(lambda r: r["async_best"]["miss"]),
                                          be_thr=pool(lambda r: r["async_best"].get("be_thr"))),
                    **{f"fixed_polite_{b}_cells": dict(nb=pool(lambda r, b=b: r[f"fixed_polite_{b}"]["nb"]),
                                                       miss=pool(lambda r, b=b: r[f"fixed_polite_{b}"]["miss"]),
                                                       be_thr=pool(lambda r, b=b: r[f"fixed_polite_{b}"].get("be_thr")),
                                                       n_within=sum(res[m][f"fixed_polite_{b}"]["within"] for m in MODELS)) for b in BOUNDS})
        for rt in ("async-best", "edgeadart-typed", "edgeadart", "oracle-polite", "known-kind"):
            if all(res[m]["measured"][rt]["nb"] is not None for m in MODELS):
                summ[f"{rt}_measured"] = dict(nb=pool(lambda r, rt=rt: r["measured"][rt]["nb"]),
                                              miss=pool(lambda r, rt=rt: r["measured"][rt]["miss"]),
                                              be_thr=pool(lambda r, rt=rt: r["measured"][rt]["be_thr"]))
        summ["async_best_cell_error"] = summ["async_best_cells"]["nb"] - summ["async-best_measured"]["nb"]
        if kind == "lat": summ["async_best_cell_error_be_thr"] = summ["async_best_cells"]["be_thr"] - summ["async-best_measured"]["be_thr"]
        out[ev] = dict(per_model=res, pooled=summ)
        print(f"== {ev} ({metric}, model-mean)")
        for k, v in summ.items():
            print(f"  {k:28s}", v if not isinstance(v, dict) else f"nb {v['nb']:.3f}  own miss {100 * v['miss']:.2f}%  be_thr {v['be_thr']}" + (f"  within {v['n_within']}/6" if "n_within" in v else ""))
        for m in MODELS:
            r = res[m]
            print(f"  {m:20s} async-best {r['async_best']['cfg']:12s} {r['async_best']['nb']:.3f} | fixed-polite(2%) "
                  f"{r['fixed_polite_0.02']['cfg']:12s} {r['fixed_polite_0.02']['nb']:.3f} miss {100 * r['fixed_polite_0.02']['miss']:.2f}% | "
                  f"(0.5%) {r['fixed_polite_0.005']['cfg']:12s} {r['fixed_polite_0.005']['nb']:.3f} {'' if r['fixed_polite_0.005']['within'] else '(none within)'} | typed meas "
                  f"{r['measured']['edgeadart-typed']['nb']:.3f} | async-best meas {r['measured']['async-best']['nb']:.3f}")
    json.dump(out, open(f"{R}/fixed_polite_exploratory.json", "w"), indent=1)
