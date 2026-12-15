import collections, glob, gzip, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results")
WARMUP = 3.0


def scheduled(tr, seed):

    rng = np.random.default_rng(seed)
    plan = [dict(tr["phases"][0], dur=WARMUP)] + list(tr["phases"])
    starts = [b for _, b in tr["bounds"]]
    rids = collections.defaultdict(list)
    for r in tr["records"]: rids[r["phase"] + 1].append(r["rid"])
    first = {pi: min(v) for pi, v in rids.items()}
    count = {pi: len(v) for pi, v in rids.items()}
    count[0] = first[1]
    out, rid = {}, 0
    for pi, ph in enumerate(plan):
        nxt = starts[pi] + rng.exponential(1 / ph["rate"])
        for _ in range(count.get(pi, 0)):
            out[rid] = nxt; rid += 1; nxt += rng.exponential(1 / ph["rate"])
    return out


def run_stats(f):
    tr = json.load(gzip.open(f)); m = tr["args"]["model"]
    rt, seed = os.path.basename(f)[len(m) + 1:-8].rsplit("_s", 1); seed = int(seed)
    sch = scheduled(tr, seed); slo = tr["slo"]
    recs = [r for r in tr["records"] if r["phase"] >= 0]
    ok = all(r["rid"] in sch for r in recs) and len(sch) == max(r["rid"] for r in recs) + 1
    lag = np.array([r["arrive"] - sch[r["rid"]] for r in recs])
    miss_rec = float(np.mean([r["dropped"] or r["lat"] > slo for r in recs]))
    miss_sch = float(np.mean([r["dropped"] or r["arrive"] + r["lat"] - sch[r["rid"]] > slo for r in recs]))
    return dict(model=m, rt=rt, seed=seed, rebuilt=bool(ok and lag.min() > -1e-6), n=len(recs),
                lag_ms_mean=float(lag.mean() * 1e3), lag_ms_p99=float(np.percentile(lag, 99) * 1e3),
                lag_ms_max=float(lag.max() * 1e3), miss_recorded=miss_rec, miss_scheduled=miss_sch,
                per_phase=[sum(1 for r in recs if r["phase"] == p) for p in range(len(tr["phases"]))])


if __name__ == "__main__":
    out = {}
    for name in ["traces_y7"] + sorted(os.path.basename(d) for d in glob.glob(os.path.join(HERE, "traces_fd_*"))
                                       if "smoke" not in d):
        files = sorted(glob.glob(os.path.join(HERE, name, "*.json.gz")))
        if not files: continue
        rows = [run_stats(f) for f in files]

        by = collections.defaultdict(list)
        for r in rows: by[(r["model"], r["seed"])].append(tuple(r["per_phase"]))
        differ = sum(1 for v in by.values() if len(set(v)) > 1)
        arms = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in rows:
            arms[r["rt"]]["miss_recorded"].append(r["miss_recorded"]); arms[r["rt"]]["miss_scheduled"].append(r["miss_scheduled"])
        out[name] = dict(runs=len(rows), rebuilt=sum(r["rebuilt"] for r in rows), seeds_with_differing_counts=differ,
                         seed_groups=len(by), lag_ms_mean=float(np.mean([r["lag_ms_mean"] for r in rows])),
                         lag_ms_p99_max=float(max(r["lag_ms_p99"] for r in rows)), lag_ms_max=float(max(r["lag_ms_max"] for r in rows)),
                         arms={rt: {k: float(np.mean(v)) for k, v in d.items()} for rt, d in arms.items()}, rows=rows)
        if name == "traces_y7":
            rule = json.load(open(f"{R}/y7_rule.json"))["models"]
            ys = [m for m, d in rule.items() if d["yields"]]
            out[name]["yielding_models"] = {rt: {k: float(np.mean([r[k] for r in rows if r["rt"] == rt and r["model"] in ys]))
                                                 for k in ("miss_recorded", "miss_scheduled")} for rt in arms}
        print(name, json.dumps({k: v for k, v in out[name].items() if k != "rows"}, indent=1))
    json.dump(out, open(f"{R}/arrivals_exploratory.json", "w"), indent=1)
