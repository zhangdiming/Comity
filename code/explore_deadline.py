import argparse, collections, glob, json, statistics


def cell_test(pattern, arms):
    v = collections.defaultdict(list)
    for f in sorted(glob.glob(pattern)):
        if "mps" in f or "crash" in f: continue
        for l in open(f):
            r = json.loads(l)
            if r.get("load") is None or r.get("arm") not in arms or r.get("ct_miss") is None: continue
            v[(r["arm"], r["cotenant"])].append(r["ct_miss"])
    return {f"{arm}/{ct}": dict(runs=len(x), mean=statistics.mean(x), max=max(x)) for (arm, ct), x in sorted(v.items())}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--json", default="results/deadline_exploratory.json")
    a = ap.parse_args()
    out = {"note": "exploratory, not in any plan, run after the registered analyses (revision r13, review C033); "
                   "shares of the co-tenant's releases or jobs later than its period"}
    out["cell_test_1"] = cell_test("results/yield_cells_*.jsonl", ("typed", "yield", "predict", "react", "predict-shift"))
    out["cell_test_2"] = cell_test("results/yield6_cells_*.jsonl", ("typed", "yield2", "aimd", "mps-low"))
    y7 = json.load(open("results/y7_summary.json"))
    out["fifth_timeline"] = {m: {arm: v[arm]["late_period"] for arm in v} for m, v in y7["per_model"].items()}
    for k in ("cell_test_1", "cell_test_2"):
        for key, s in out[k].items(): print(f"{k} {key:28s} mean {100 * s['mean']:.3f}%  max {100 * s['max']:.2f}%  runs {s['runs']}")
    for m, v in out["fifth_timeline"].items(): print("fifth", m, {arm: f"{100 * x:.4f}%" for arm, x in v.items()})
    json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
