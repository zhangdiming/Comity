import collections, glob, json, os
import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results")
MODELS = ("yolo11n", "mobilenetv3_small", "efficientnet_lite0", "yolov8n", "yolo11n_seg", "deit_tiny")
NEW = ("lat_d1", "lat_d2")
NEIGH = json.load(open(os.path.join(HERE, "r24_neigh.json")))
ARMS = ("typed", "nowait", "yield2", "yield3", "mps-low")


def load(models, pats=("r24c1_cells_{}.jsonl", "r24c1_mps_{}.jsonl")):
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    files = [os.path.join(R, pat.format(m)) for m in models for pat in pats]
    for f in filter(os.path.exists, files):
        for line in open(f):
            r = json.loads(line)
            if r["load"] is None: continue
            by[(r["model"], r["cotenant"], r["load"])][r["arm"]].append(r)
    return by


def cell_means(by):
    out = {}
    for k, arms in by.items():
        a99 = NEIGH[k[1]]["d15_ms"] / 1.5; d = {}
        for arm, rs in arms.items():
            d[arm] = dict(n=len(rs), miss=100 * np.mean([r["miss"] for r in rs]),
                          dmiss15=100 * np.mean([r["ct_dmiss1.5"] for r in rs]), dmiss2=100 * np.mean([r["ct_dmiss2"] for r in rs]),
                          r99=np.mean([r["ct_p99"] for r in rs]) / a99, ct_p99=np.mean([r["ct_p99"] for r in rs]),
                          ctmiss=100 * np.mean([r["ct_miss"] for r in rs]),
                          margin=np.mean([r["margin_mean"] for r in rs if r.get("margin_mean") is not None])
                          if any(r.get("margin_mean") is not None for r in rs) else None)
        out[k] = d
    return out


def paired(cm, a, b, q, shift=0.0, keys=None):
    ks = [k for k in (keys or sorted(cm)) if a in cm[k] and b in cm[k]]
    d = np.array([cm[k][a][q] - cm[k][b][q] - shift for k in ks])
    nz = d[d != 0]
    p = float(wilcoxon(nz, alternative="less").pvalue) if len(nz) >= 1 else None
    per = collections.defaultdict(list)
    for k, v in zip(ks, d + shift): per[k[0]].append(v)
    pm = {m: float(np.mean(v)) for m, v in per.items()}
    rng = np.random.default_rng(0); ms = sorted(per); boot = []
    for _ in range(10000):
        s = rng.choice(len(ms), len(ms)); boot.append(np.mean(sum((per[ms[i]] for i in s), [])))
    return dict(n=len(ks), n_nonzero=int(len(nz)), mean_diff=float(np.mean(d + shift)) if len(d) else None,
                median_diff=float(np.median(d + shift)) if len(d) else None, p=p,
                lower=int(np.sum(d + shift < 0)), higher=int(np.sum(d + shift > 0)),
                models_expected_sign=int(sum(v < shift if shift else v < 0 for v in pm.values())), per_model=pm,
                boot95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))])


def holm(ps):
    order = sorted(ps, key=lambda k: ps[k]); out, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[k])); out[k] = run
    return out


def arm_summary(cm, keys):
    s = {}
    for arm in ARMS:
        ks = [k for k in keys if arm in cm[k]]
        if not ks: continue
        s[arm] = dict(cells=len(ks), **{q: float(np.mean([cm[k][arm][q] for k in ks])) for q in ("miss", "dmiss15", "dmiss2", "r99", "ctmiss")},
                      within_budget=int(sum(cm[k][arm]["miss"] <= 2.0 for k in ks)))
    return s


def c1():
    cm = cell_means(load(MODELS)); keys = sorted(cm)
    h = dict(H1a=paired(cm, "yield3", "typed", "dmiss15"), H1b=paired(cm, "yield3", "nowait", "dmiss15"),
             H2=paired(cm, "yield3", "nowait", "miss", shift=1.0))
    adj = holm({k: v["p"] for k, v in h.items()})
    for k in h: h[k]["p_holm"] = adj[k]
    newk = [k for k in keys if k[1] in NEW]
    sec = dict(
        dmiss2_vs_typed=paired(cm, "yield3", "typed", "dmiss2"), dmiss2_vs_nowait=paired(cm, "yield3", "nowait", "dmiss2"),
        r99_vs_typed=paired(cm, "yield3", "typed", "r99"), r99_vs_nowait=paired(cm, "yield3", "nowait", "r99"),
        yield3_vs_yield2_miss_where_yield2_over=paired(cm, "yield3", "yield2", "miss",
                                                       keys=[k for k in keys if cm[k]["yield2"]["miss"] > 2.0]),
        yield3_vs_yield2_dmiss15=paired(cm, "yield3", "yield2", "dmiss15"),
        yield3_vs_mps_dmiss15=paired(cm, "yield3", "mps-low", "dmiss15"),
        yield3_vs_mps_miss=paired(cm, "yield3", "mps-low", "miss"),
        new_neighbours=dict(H1a=paired(cm, "yield3", "typed", "dmiss15", keys=newk),
                            H1b=paired(cm, "yield3", "nowait", "dmiss15", keys=newk),
                            H2=paired(cm, "yield3", "nowait", "miss", shift=1.0, keys=newk)),
        arms=arm_summary(cm, keys), arms_new=arm_summary(cm, newk))
    cells = [dict(model=k[0], cotenant=k[1], load=k[2], **{a: v for a, v in cm[k].items()}) for k in keys]
    return dict(n_cells=len(keys), hypotheses=h, secondary=sec, cells=cells)


def c2():
    f = os.path.join(R, "r24_check.json")
    if not os.path.exists(f): return None
    chk = json.load(open(f)); d = chk["yolov8n_seg"]
    cm = cell_means(load(("yolov8n_seg",))); keys = sorted(cm)
    if not keys: return dict(check=d)
    ratio = lambda a: float(np.mean([cm[k][a]["ct_p99"] / cm[k]["typed"]["ct_p99"] for k in keys]))
    miss = lambda a: float(np.mean([cm[k][a]["miss"] for k in keys]))
    r2, r3 = ratio("yield2"), ratio("yield3")
    out = dict(check=d, cells=len(keys), ratio_c1_yield2=r2, ratio_c1_yield3=r3, miss_typed=miss("typed"),
               miss_yield2=miss("yield2"), miss_yield3=miss("yield3"),
               c1_rule_yields=bool(r2 <= chk["RATIO"] and miss("yield2") <= miss("typed") + 100 * chk["MISS"]),
               dmiss15_yield2_vs_typed=paired(cm, "yield2", "typed", "dmiss15"),
               dmiss15_yield3_vs_typed=paired(cm, "yield3", "typed", "dmiss15"),
               r99_yield3_vs_typed=paired(cm, "yield3", "typed", "r99"))
    out["agrees"] = out["c1_rule_yields"] == d["yields"]
    out["cells_detail"] = [dict(cotenant=k[1], load=k[2], **cm[k]) for k in keys]
    return out


def c3():
    out = {}
    for f in sorted(glob.glob(os.path.join(R, "r24c3_xuser_*.jsonl"))):
        by = collections.defaultdict(list); join = []
        for line in open(f):
            r = json.loads(line)
            if r["arm"] == "mps-join": join.append(dict(announced=r["announced"], waited_s=r["waited_s"], state=r["state"]["state"],
                                                        rc=r["state"].get("rc"), log_tail=(r.get("log_tail") or "")[-300:]))
            elif r["load"] is not None: by[(r["owner"], r["arm"])].append(r)
        a99 = NEIGH["lat_h4"]["d15_ms"] / 1.5
        out[os.path.basename(f)] = dict(join=join, arms={f"{o}:{a}": dict(
            n=len(rs), miss=100 * np.mean([r["miss"] for r in rs]), dmiss15=100 * np.mean([r["ct_dmiss1.5"] for r in rs]),
            dmiss2=100 * np.mean([r["ct_dmiss2"] for r in rs]), r99=np.mean([r["ct_p99"] for r in rs]) / a99)
            for (o, a), rs in sorted(by.items())})
    return out


if __name__ == "__main__":
    s = dict(c1=c1(), c2=c2(), c3=c3())
    h = s["c1"]["hypotheses"]
    for k, v in h.items():
        print(k, "n", v["n"], "nonzero", v["n_nonzero"], "mean %.3f median %.3f" % (v["mean_diff"], v["median_diff"]),
              "lower/higher", v["lower"], v["higher"], "p %.3g holm %.3g" % (v["p"], v["p_holm"]),
              "models", v["models_expected_sign"], "boot", np.round(v["boot95"], 3))
    for arm, v in s["c1"]["secondary"]["arms"].items(): print(arm, {q: round(x, 3) for q, x in v.items()})
    print("C2", {k: v for k, v in (s["c2"] or {}).items() if k not in ("cells_detail",)})
    for f, v in s["c3"].items(): print("C3", f, v["join"], {k: {q: round(x, 3) for q, x in a.items()} for k, a in v["arms"].items()})
    json.dump(s, open(os.path.join(R, "r24_summary.json"), "w"), indent=1, default=float)
