import collections, glob, json
import analyze_c019 as A

R = "results/"


def pairs(rows, cond, metric):
    alone = {r["model"]: r for r in rows if r["cfg"] == "alone" and r["cond"] == cond}
    by = collections.defaultdict(list)
    for r in rows:
        if r["cfg"] != "alone" and r["cond"] == cond: by[(r["model"], r["load"])].append(r)
    out = {}
    for (m, load), rs in sorted(by.items()):
        best = min(r["miss"] for r in rs); ok = [r for r in rs if r["miss"] <= best + 0.005 and r["miss"] <= 0.02]
        v = {}
        for p in ("gpur", "gpud"):
            q = [r for r in ok if r["cfg"].startswith(p + "-")]
            if metric == "thr":
                q = [r for r in q if r.get("ct_gpu_rate")]
                v[p] = max(q, key=lambda r: r["ct_gpu_rate"]) if q else None
            else:
                q = [r for r in q if r.get(metric) is not None]
                v[p] = min(q, key=lambda r: r[metric]) if q else None
        if v["gpur"] is None or v["gpud"] is None: continue
        if metric == "thr":
            gap = v["gpud"]["ct_gpu_rate"] / v["gpur"]["ct_gpu_rate"] - 1
            val = {p: v[p]["ct_gpu_rate"] / alone[m]["ct_gpu_rate"] for p in v}
        else:
            gap = v["gpur"][metric] / v["gpud"][metric] - 1; val = {p: v[p][metric] for p in v}
        out[(m, load)] = dict(gpur=v["gpur"]["cfg"], gpud=v["gpud"]["cfg"], sel_gap=gap, sel_value=val,
                              sel_miss={p: v[p]["miss"] for p in v})
    return out


if __name__ == "__main__":
    reg = sum((A.load(R + f"{f}_{m}.jsonl") for m in A.MODELS for f in ("charac2", "charac3")), [])
    c7 = sum((A.load(p) for p in sorted(glob.glob(R + "charac7_*.jsonl")) if "crashed" not in p), [])
    sets = {"be32": {"S1": pairs(reg, "gpu1", "thr"), "S2": pairs(c7, "be32", "thr")},
            "per16": {"S1": pairs(reg, "lat_gpu", "ct_p99"), "S2": pairs(c7, "per16", "ct_p99")}}
    out = {}
    for cond, ss in sets.items():
        for s, ps in ss.items():
            for (m, load), v in ps.items():
                out.setdefault(cond, {}).setdefault(m, {}).setdefault(str(load), {})[s] = v
    json.dump(out, open(R + "r21b_frozen.json", "w"), indent=1, sort_keys=True)
    for cond, ss in sets.items():
        print(cond, {s: len(ps) for s, ps in ss.items()},
              "distinct configurations", sum(len({c for s in v.values() for c in (s["gpur"], s["gpud"])})
                                              for mm in out[cond].values() for v in mm.values()))
