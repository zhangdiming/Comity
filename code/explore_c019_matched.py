import argparse, collections, glob, json, statistics

import analyze_c019 as A

CONDS = [("gpu1", "registered", "thr", "gpur"), ("lat_gpu", "registered", "ct_p99", "gpud"),
         ("be32", "charac7", "thr", "gpur"), ("be16", "charac7", "thr", "gpur"),
         ("per16", "charac7", "ct_p99", "gpud"), ("per32", "charac7", "ct_p99", "gpud")]


def matched(rows, cond, metric):
    by = collections.defaultdict(list)
    for r in rows:
        if r["cfg"] != "alone" and r["cond"] == cond: by[(r["model"], r["load"])].append(r)
    out = {}
    for key, rs in sorted(by.items()):
        best = min(r["miss"] for r in rs)
        ok = {r["cfg"]: r for r in rs if r["miss"] <= best + 0.005 and r["miss"] <= 0.02}
        gaps = []
        for c, r in ok.items():
            if not c.startswith("gpur-"): continue
            d = ok.get("gpud-" + c[5:])
            if d is None: continue
            if metric == "thr":
                if r.get("ct_gpu_rate") and d.get("ct_gpu_rate"): gaps.append(d["ct_gpu_rate"] / r["ct_gpu_rate"] - 1)
            elif r.get(metric) and d.get(metric):
                gaps.append(r[metric] / d[metric] - 1)
        if gaps: out[key] = (statistics.median(gaps), len(gaps))
    return out


def cls(g):
    return "gpud" if g > A.TIE else "gpur" if g < -A.TIE else "tie"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--json", default="results/c019_matched_exploratory.json")
    a = ap.parse_args()
    reg = sum((A.load(f"results/{f}_{m}.jsonl") for m in A.MODELS for f in ("charac2", "charac3")), [])
    c7 = sum((A.load(p) for p in sorted(glob.glob("results/charac7_*.jsonl"))), [])
    out = {"note": "exploratory, not in any plan, run after the registered analyses (revision r13, review C031)"}
    model_p = {}
    for cond, src, metric, expected in CONDS:
        rows = reg if src == "registered" else c7
        m = matched(rows, cond, metric)
        n = collections.Counter(cls(g) for g, _ in m.values())
        pm = collections.defaultdict(list)
        for (mod, _), v in A.cells(rows, cond, metric).items():
            if not isinstance(v, str) and cls(v[0]) != "tie": pm[mod].append(cls(v[0]))
        votes = collections.Counter(v[0] if len(set(v)) == 1 else "mixed" for v in pm.values())
        out[cond] = dict(source=src, expected=expected,
                         matched=dict(cells=len(m), counts=dict(n), pairs_per_cell=sorted(k for _, k in m.values())),
                         per_model=dict(models=len(pm), votes=dict(votes), cells_per_model={k: len(v) for k, v in pm.items()}))
        if cond in ("be16", "per32"):
            opp = "gpud" if expected == "gpur" else "gpur"
            model_p[cond] = (A.sign_p(votes[expected], votes[expected] + votes[opp]),
                             A.sign_p(votes[opp], votes[expected] + votes[opp]))
        print(f"{cond:8s} matched: {len(m):2d} cells {dict(n)}   per model: {dict(votes)}")
    ps = [model_p["be16"][0], model_p["be16"][1], model_p["per32"][0], model_p["per32"][1]]
    adj = A.holm(ps)
    out["model_level_sign_tests"] = dict(be16=dict(p_expected=ps[0], p_opposite=ps[1], holm_expected=adj[0], holm_opposite=adj[1]),
                                         per32=dict(p_expected=ps[2], p_opposite=ps[3], holm_expected=adj[2], holm_opposite=adj[3]))
    print("model-level sign tests (Holm over four):", json.dumps(out["model_level_sign_tests"]))
    json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
