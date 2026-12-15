import gzip
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from analyze_r30_v2 import t_ci95

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIX, FULL, REACT, NOWAIT = "fixed-no-yield", "comity-full", "comity-reactive", "comity-nowait"
MN = "mobilenetv3_small"
DP = "dmiss_period_mean"


def exact_less(diffs, *, pratt=True):

    diffs = [round(x, 12) for x in diffs]
    if not pratt:
        diffs = [x for x in diffs if x]
    counts = Counter(map(abs, diffs))
    rank2, offset = {}, 0
    for value, n in sorted(counts.items()):
        rank2[value] = 2 * offset + n + 1
        offset += n
    observed = sum(rank2[x] for x in diffs if x > 0)
    ways = Counter({0: 1})
    n = 0
    for x in diffs:
        if x:
            r = rank2[abs(x)]
            ways.update({s + r: count for s, count in ways.items()})
            n += 1
    return sum(count for s, count in ways.items() if s <= observed) / 2**n


def telemetry(samples):
    events = {}
    if not samples:
        raise ValueError("No telemetry samples")
    for field in ("throttle", "clk_cap"):
        if any(s.get(field) is None for s in samples):
            raise ValueError(f"Missing telemetry field {field}")
        events[field] = sum(s[field] != 0 for s in samples)
    return dict(samples=len(samples), **events)


def own_misses(rows, slo):
    return sum(r["dropped"] or r["lat"] > slo for r in rows)


def replay(index, cal):
    counts, seen, phase = Counter(), set(), {}
    for path in sorted((ROOT / "traces_r30_admit").glob("*.json.gz")):
        with gzip.open(path) as f:
            tr = json.load(f)
        model, arm = tr["args"]["model"], tr["runtime"]
        seed = int(path.name.split("_s")[-1].split(".")[0])
        key = model, seed, arm
        if key in seen:
            raise ValueError(f"Repeated run {key}")
        seen.add(key)
        row = index[key]
        records = tr["records"]
        rates = []
        for i, series in tr["ct_lat"].items():
            period = cal["neigh"][tr["phases"][int(i)]["lat"]]["period_ms"]
            rates.append(mean(x is None or x > period for x in series["lat_ms"]))
        if (len(rates) != 4 or len(records) != tr["sent"] or
                round(mean(rates), 5) != row[DP] or
                round(own_misses(records, tr["slo"]) / len(records), 5) != row["miss"]):
            raise ValueError(f"Run mismatch {key}")
        counts.update(telemetry(tr["telemetry"]))
        counts["sent"] += tr["sent"]
        if (model, seed) == (MN, 72) and arm in (FIX, NOWAIT, FULL):
            rows = [r for r in records if r["phase"] == 4]
            phase[arm] = dict(phase=tr["phases"][4], n=len(rows),
                              misses=own_misses(rows, tr["slo"]))
    if seen != set(index):
        raise ValueError("Missing or unexpected traces")
    return dict(**counts, runs=len(seen), mobilenet_s72_phase4=phase)


def main():
    cal = json.loads((RESULTS / "r30_calib.json").read_text())
    rows = [json.loads(s) for s in (RESULTS / "r30_admit_stats.jsonl").read_text().splitlines()]
    index = {(r["model"], r["seed"], r["rt"]): r for r in rows}
    models = sorted(cal["admission"])
    admit = cal["admitted_models"]
    seeds = (71, 72, 73)
    if len(index) != len(rows) or len(index) != 123:
        raise ValueError("Expected 123 distinct R30 records")
    keys = [(m, s) for m in models for s in seeds]
    fixed = [index[m, s, FIX] for m, s in keys]

    def policy(arm, eligible):
        return [index[m, s, arm if m in eligible else FIX] for m, s in keys]

    def rates(group):
        return dict(dp_pct=100*mean(r[DP] for r in group),
                    own_pct=100*mean(r["miss"] for r in group),
                    within_budget=sum(r["miss"] <= .02 for r in group), n=len(group))

    selected = policy(FULL, admit)
    tests = {}
    for metric, margin in [(DP, 0), ("miss", 1)]:
        diffs = [100*(r[metric] - f[metric]) - margin for r, f in zip(selected, fixed)]
        clustered = [mean(diffs[j:j+3]) for j in range(0, len(diffs), 3)]
        tests[metric] = dict(run=exact_less(diffs), model=exact_less(clustered),
                             margin_pp=margin, nonzero_runs=sum(d != 0 for d in diffs),
                             nonzero_models=sum(d != 0 for d in clustered))
    d = [100*mean(index[m,s,FULL][DP] - index[m,s,REACT][DP] for s in seeds) for m in admit]
    result = dict(kind="post-run audit", exact_tests=tests, fixed=rates(fixed),
                  policy=rates(selected), exploratory_reactive=rates(policy(REACT, admit)),
                  exploratory_keep_mobilenet_fixed=rates(policy(FULL, set(admit)-{MN})),
                  full_minus_reactive_pp=mean(d), model_ci_pp=t_ci95(d),
                  tracker_cpu_ms={a: mean(index[m,s,a]["tracker_cpu_ms"] for m in admit
                                          for s in seeds) for a in (FULL, REACT)},
                  replay=replay(index, cal))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
