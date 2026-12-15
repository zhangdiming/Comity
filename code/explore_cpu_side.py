import collections, glob, json, os
import analyze_c019 as A

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results")
CONDS = (("gpu1", "reg", "thr", "gpur"), ("lat_gpu", "reg", "ct_p99", "gpud"), ("be32", "c7", "thr", "gpur"),
         ("be16", "c7", "thr", "gpur"), ("per16", "c7", "ct_p99", "gpud"), ("per32", "c7", "ct_p99", "gpud"))
TIE = 0.01


def better(a, b, metric):

    return a > b * (1 + TIE) if metric == "thr" else a < b / (1 + TIE)


if __name__ == "__main__":
    reg = sum((A.load(f"{R}/{f}_{m}.jsonl") for m in A.MODELS for f in ("charac2", "charac3")), [])
    c7 = sum((A.load(p) for p in sorted(glob.glob(f"{R}/charac7_*.jsonl"))), [])
    out = {"note": "exploratory (revision r14, review C036), not in any plan, run after the registered analyses",
           "conditions": {}}
    tot = collections.Counter()
    for cond, src, metric, named in CONDS:
        by = collections.defaultdict(list)
        for r in (reg if src == "reg" else c7):
            if r["cfg"] != "alone" and r["cond"] == cond: by[(r["model"], r["load"])].append(r)
        val = (lambda r: r.get("ct_gpu_rate")) if metric == "thr" else (lambda r: r.get("ct_p99"))
        cells, n = [], 0
        for (model, load), rs in sorted(by.items()):
            best = min(r["miss"] for r in rs)
            ok = [r for r in rs if r["miss"] <= best + 0.005 and r["miss"] <= 0.02]
            bp = {}
            for r in ok:
                p, v = r["cfg"].split("-")[0], val(r)
                if not v: continue
                if p not in bp or (v > bp[p][0] if metric == "thr" else v < bp[p][0]): bp[p] = (v, r["cfg"])
            if "gpur" not in bp or "gpud" not in bp: continue
            n += 1
            cpu = [bp[p] for p in ("cpu", "cpus") if p in bp]
            if not cpu: continue
            c = max(cpu) if metric == "thr" else min(cpu)
            g_named = bp[named][0]
            g_best = max(bp["gpur"][0], bp["gpud"][0]) if metric == "thr" else min(bp["gpur"][0], bp["gpud"][0])
            if better(c[0], g_named, metric):
                gap = c[0] / g_named - 1 if metric == "thr" else g_named / c[0] - 1
                cells.append(dict(model=model, load=load, cpu_side=c[1], cpu_side_value=c[0], named=bp[named][1],
                                  named_value=g_named, gpur=bp["gpur"][0], gpud=bp["gpud"][0], gap=gap,
                                  beats_both_gpu=better(c[0], g_best, metric)))
        out["conditions"][cond] = dict(metric="GPU co-tenant inferences/s" if metric == "thr" else "co-tenant p99 (ms)",
                                       named=named, comparable_cells=n, cpu_side_better=cells)
        tot["cells"] += n; tot["cpu_side_better"] += len(cells); tot["beats_both"] += sum(c["beats_both_gpu"] for c in cells)
        print(f"{cond:8s} comparable {n:2d}  CPU-side better than {named} by >1%: {len(cells)}")
        for c in cells:
            print(f"    {c['model']:18s} {c['load']}: {c['cpu_side']:12s} {c['cpu_side_value']:.2f} vs {c['named']:12s} "
                  f"{c['named_value']:.2f} ({100 * c['gap']:.1f}%; gpur {c['gpur']:.2f}, gpud {c['gpud']:.2f}; "
                  f"beats both {c['beats_both_gpu']})")
    gaps = [c["gap"] for v in out["conditions"].values() for c in v["cpu_side_better"]]
    out["total"] = dict(tot, gap_min=min(gaps), gap_max=max(gaps))
    print("total", out["total"])
    json.dump(out, open(f"{R}/cpu_side_exploratory.json", "w"), indent=1)
