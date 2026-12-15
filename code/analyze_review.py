import collections, glob, gzip, json, os
import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
H = os.path.dirname(os.path.abspath(__file__))
TESTS = {"Y2": ("traces_yield", "announced-yield", "announced"), "Y3": ("traces_yield3", "announced2-yield", "announced2"),
         "Y4": ("traces_lead", "announced2-yield-lead", "announced2-lead"), "Y5": ("traces_unseen", "announced2-yield-lead", "announced2-lead")}
PERIODIC = (1, 3, 5, 6, 8)


def saturation(model):

    rows = [json.loads(l) for l in open(f"{R}/charac_{model}.jsonl")]
    return max(r["rate"] for r in rows if r["cond"] == "nominal" and r["miss"] < 0.02)


def model_rt_seed(f, tr):
    m = tr["args"]["model"]; rt, seed = os.path.basename(f)[len(m) + 1:-8].rsplit("_s", 1)
    return m, rt, int(seed)


def c008(tr, sat):
    rs = [r for r in tr["records"] if "deq" in r.get("stages", {})]
    arr = np.sort([r["arrive"] for r in tr["records"]]); deq = np.sort([r["arrive"] + r["stages"]["deq"] for r in rs])
    steps = np.arange(2.0, tr["duration"], 0.25)
    a = (np.searchsorted(arr, steps) - np.searchsorted(arr, steps - 2.0)) / 2.0
    d = (np.searchsorted(deq, steps) - np.searchsorted(deq, steps - 2.0)) / 2.0
    ok = a > 0
    out = dict(ratio=(d[ok] / a[ok]).tolist(), below90=int(np.sum(d[ok] < 0.9 * a[ok])), steps=int(ok.sum()),
               branch_differs=int(np.sum((d > 0.7 * sat) != (a > 0.7 * sat))))
    g = [(r["arrive"], r["arrive"] + r["stages"]["gate"], r["dropped"] or r["lat"] > tr["slo"], r["phase"])
         for r in tr["records"] if "gate" in r.get("stages", {})]
    g.sort(); ga = np.array([x[1] for x in g])
    nxt = np.concatenate([np.minimum.accumulate(ga[::-1])[::-1][1:], [np.inf]])
    over = ga > nxt; miss = np.array([x[2] for x in g]); ph = np.array([x[3] for x in g])
    out.update(n_gate=len(g), overtaken=int(over.sum()), overtaken_ms=((ga - nxt)[over] * 1e3).tolist(),
               missed=int(miss.sum()), missed_overtaken=int((miss & over).sum()),
               overtaken_periodic=int((over & np.isin(ph, PERIODIC)).sum()), n_periodic=int(np.isin(ph, PERIODIC).sum()))
    return out


def tight(tr):
    out = []
    for k, v in tr["ct_lat"].items():
        P = tr["phases"][int(k)]
        if not P.get("gpulat") or int(k) not in PERIODIC: continue
        a = tr["alone"][P.get("lat", "lat_gpu")]["ct_p99"]; per = 1e3 / float(P["gpulat"].split(":")[1])
        lat = np.array([1e9 if x is None else x for x in v["lat_ms"]])
        if len(lat): out.append((int(k), P.get("lat"), float(np.mean(lat > 2 * a)), float(np.mean(lat > per)), len(lat)))
    return out


if __name__ == "__main__":
    S = {}
    sats = {}
    rate, gate, modes, late = {}, {}, {}, {}
    for t, (d, yes, no) in TESTS.items():
        ratio, acc = [], collections.Counter(); otm = []; mo = collections.defaultdict(list); lt = collections.defaultdict(list)
        for f in sorted(glob.glob(f"{H}/{d}/*.json.gz")):
            tr = json.load(gzip.open(f)); m, rt, seed = model_rt_seed(f, tr)
            if rt not in (yes, no): continue
            for ph, cond, l2, lp, n in tight(tr): lt[rt].append(dict(model=m, seed=seed, phase=ph, cond=cond, late2=l2, late_period=lp, n=n))
            if rt != yes: continue
            if m not in sats: sats[m] = saturation(m)
            x = c008(tr, sats[m]); ratio += x.pop("ratio"); otm += x.pop("overtaken_ms"); acc.update(x)
        rate[t] = dict(arm=yes, steps=acc["steps"], ratio_p5=float(np.percentile(ratio, 5)), ratio_median=float(np.median(ratio)),
                       ratio_p95=float(np.percentile(ratio, 95)), below90=acc["below90"] / acc["steps"],
                       branch_differs=acc["branch_differs"] / acc["steps"])
        gate[t] = dict(arm=yes, requests=acc["n_gate"], overtaken=acc["overtaken"] / acc["n_gate"],
                       overtaken_periodic=acc["overtaken_periodic"] / acc["n_periodic"],
                       overtaken_ms_median=float(np.median(otm)) if otm else None, overtaken_ms_p99=float(np.percentile(otm, 99)) if otm else None,
                       missed=acc["missed"] / acc["n_gate"], missed_overtaken_share=acc["missed_overtaken"] / max(acc["missed"], 1),
                       miss_if_overtaken=acc["missed_overtaken"] / max(acc["overtaken"], 1),
                       miss_if_not=(acc["missed"] - acc["missed_overtaken"]) / max(acc["n_gate"] - acc["overtaken"], 1))
        late[t] = {rt: dict(late2=float(np.mean([r["late2"] for r in v])), late_period=float(np.mean([r["late_period"] for r in v])),
                            phases=len(v),
                            by_cotenant={c: dict(late2=float(np.mean([r["late2"] for r in v if r["cond"] == c])),
                                                 late_period=float(np.mean([r["late_period"] for r in v if r["cond"] == c])))
                                         for c in sorted({r["cond"] for r in v})}) for rt, v in lt.items()}
    S["C008_rate"], S["C008_gate_order"], S["C003_late"] = rate, gate, late

    cells, md = {}, collections.defaultdict(lambda: collections.defaultdict(list))
    for f in sorted(glob.glob(f"{R}/yield6_cells_*.jsonl")):
        alone, by = {}, collections.defaultdict(list)
        for r in map(json.loads, open(f)):
            if r["arm"] == "alone": alone[r["cotenant"]] = r["ct_p99"]
            elif r["arm"] == "alone-mps": continue
            else: by[(r["model"], r["cotenant"], r["load"], r["arm"])].append(r)
        for (m, c, L, a), rs in by.items():
            cells.setdefault(a, []).append(dict(model=m, cotenant=c, load=L, miss=float(np.mean([r["miss"] for r in rs])),
                                                ct_rel=float(np.mean([r["ct_p99"] for r in rs])) / alone[c]))
            for r in rs:
                if r.get("submitted"):
                    for q in ("predict", "react", "off", "gated", "forced", "qforced"): md[a][q].append(r.get(q, 0) / r["submitted"])
    S["C005_cells"] = {a: dict(cells=len(v), le2=sum(x["miss"] <= 0.02 for x in v), worst=max(v, key=lambda x: x["miss"]),
                               above2=sorted([x for x in v if x["miss"] > 0.02], key=lambda x: -x["miss"]),
                               ct_rel_mean=float(np.mean([x["ct_rel"] for x in v])),
                               ct_rel_mean_le2=float(np.mean([x["ct_rel"] for x in v if x["miss"] <= 0.02])))
                       for a, v in cells.items()}
    typed = {(x["model"], x["cotenant"], x["load"]): x for x in cells["typed"]}
    S["C005_yield2_vs_typed_cells"] = sorted([dict(model=x["model"], cotenant=x["cotenant"], load=x["load"], miss_y2=x["miss"],
                                                    miss_typed=typed[(x["model"], x["cotenant"], x["load"])]["miss"], ct_rel_y2=x["ct_rel"],
                                                    ct_rel_typed=typed[(x["model"], x["cotenant"], x["load"])]["ct_rel"])
                                               for x in cells["yield2"]], key=lambda x: (x["model"], x["cotenant"], x["load"]))
    S["C007_modes_y6"] = {a: {q: float(np.mean(v)) for q, v in d.items()} for a, d in md.items()}
    tl = collections.defaultdict(lambda: collections.defaultdict(list))
    for t, f in (("Y5", "unseen_tl_stats.jsonl"), ("Y4", "lead_tl_stats.jsonl"), ("Y3", "yield3_tl_stats.jsonl"), ("Y2", "yield_tl_stats.jsonl")):
        if not os.path.exists(f"{R}/{f}"): continue
        for s in map(json.loads, open(f"{R}/{f}")):
            g = s.get("gate")
            if g and g.get("submitted") and "-yield" in s["rt"]:
                for q in ("predict", "react", "off", "gated", "forced"): tl[t][q].append(g.get(q, 0) / g["submitted"])
    S["C007_modes_timelines"] = {t: {q: float(np.mean(v)) for q, v in d.items()} for t, d in tl.items()}
    json.dump(S, open(f"{R}/review_exploratory.json", "w"), indent=1)
    print(json.dumps({k: S[k] for k in ("C008_rate", "C008_gate_order", "C007_modes_y6", "C007_modes_timelines")}, indent=1))
    print(json.dumps({a: {k: v for k, v in d.items() if k != "above2"} for a, d in S["C005_cells"].items()}, indent=1))
    print(json.dumps({t: {rt: {k: v for k, v in d.items() if k != "by_cotenant"} for rt, d in x.items()} for t, x in S["C003_late"].items()}, indent=1))
