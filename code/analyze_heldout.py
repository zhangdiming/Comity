import ast, collections, glob, json, os, sys
import numpy as np
from scipy.stats import wilcoxon
from analyze_r4 import phase_rows, boot_ci

try:
    import controllers as C
except ImportError:
    import dataclasses, types
    @dataclasses.dataclass
    class Config:
        placement: str = "cpu"; workers: int = 2; depth: int = 3
        def key(self): return f"{self.placement}-w{self.workers}-d{self.depth}"
    sys.modules["edgert"] = types.SimpleNamespace(Config=Config, PLACEMENTS=("cpu", "gpur", "gpud", "cpus"))
    import controllers as C

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
TDIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "traces_heldout")
PERIODIC, EARLY, BEST_EFFORT = (1, 3, 5, 6, 8), (1, 2, 3), (2, 7)
LOADS = (0.35, 0.6, 0.8)


def paired(rows, a, b, m, phases=None, sel=lambda r: True):

    key = lambda r: (r["model"], r["seed"], r["phase"])
    ok = lambda r: r.get(m) is not None and (phases is None or r["phase"] in phases) and sel(r)
    A = {key(r): r[m] for r in rows if r["rt"] == a and ok(r)}
    B = {key(r): r[m] for r in rows if r["rt"] == b and ok(r)}
    ks = sorted(set(A) & set(B))
    if len(ks) < 6: return None
    x, y = np.array([A[k] for k in ks]), np.array([B[k] for k in ks]); d = x - y
    by_seed = collections.defaultdict(list)
    for k, v in zip(ks, d): by_seed[k[1]].append(v)
    return dict(n=len(ks), mean_diff=float(d.mean()), median_diff=float(np.median(d)),
                ci_seeds=boot_ci([np.mean(v) for v in by_seed.values()]), lower=int((d < 0).sum()),
                higher=int((d > 0).sum()), ties=int((d == 0).sum()),
                p=float(wilcoxon(x, y).pvalue) if np.any(d != 0) else 1.0)


def steady_rows(files, skip=5.0):

    import gzip
    out = []
    for f in files:
        tr = json.load(gzip.open(f)); m = tr["args"]["model"]
        rt, seed = os.path.basename(f)[len(m) + 1:-8].rsplit("_s", 1)
        for ph, v in tr["ct_lat"].items():
            P = tr["phases"][int(ph)]
            if not P.get("gpulat"): continue
            lat = np.array([np.nan if x is None else x for x in v["lat_ms"]])
            rel = np.arange(len(lat)) / float(P["gpulat"].split(":")[1]); x = lat[rel >= skip]
            if np.isfinite(x).any():
                out.append(dict(model=m, rt=rt, seed=int(seed), phase=int(ph), cond=P.get("lat"),
                                ct_p99=float(np.nanpercentile(x, 99)) / tr["alone"][P["lat"]]["ct_p99"]))
    return out


def mean_ci(rows, rt, m, phases=None, sel=lambda r: True):
    per_seed = collections.defaultdict(list)
    for r in rows:
        if r["rt"] == rt and r.get(m) is not None and (phases is None or r["phase"] in phases) and sel(r):
            per_seed[r["seed"]].append(r[m])
    xs = [np.mean(v) for v in per_seed.values()]
    return dict(mean=float(np.mean(xs)), ci=boot_ci(xs), n=sum(map(len, per_seed.values()))) if xs else None


def cells_of(model):

    rows = [json.loads(l) for f in (f"{R}/charac2_{model}.jsonl", f"{R}/charac3_{model}.jsonl", f"{R}/charac4_{model}.jsonl")
            if os.path.exists(f) for l in open(f)]
    alone = {r["cond"]: r for r in rows if r["cfg"] == "alone"}
    design, held = collections.defaultdict(dict), collections.defaultdict(dict)
    for r in rows:
        if r["cfg"] != "alone": (held if r["cond"] in ("lat_h1", "lat_h2") else design)[(r["cond"], r["load"])][r["cfg"]] = r
    return design, held, alone


def timeline_h():

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scenario_heldout.py")
    node = next(n for n in ast.parse(open(path).read()).body
                if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "TIMELINE_H")
    return eval(compile(ast.Expression(node.value), path, "eval"), {"dict": dict})


def offline(model, timeline):

    design, held, alone = cells_of(model)
    pp = C.ProfilePolite({k: v for k, v in design.items() if k[0] in C.COND.values()}, 1.0, {}, 1.0)
    ty = C.ProfilePoliteTyped({k: v for k, v in design.items() if k[0] in C.ProfilePoliteTyped.cond.values()}, 1.0, {}, 1.0)
    out = []
    for ph in PERIODIC:
        tl = timeline[ph]; L = min(LOADS, key=lambda x: abs(x - tl["load"])); cond = tl["lat"]; cell = held[(cond, L)]
        a = alone[cond]["ct_p99"]; best = min(r["miss"] for r in cell.values())
        ok = [r for r in cell.values() if r["miss"] <= best + 0.005 and r.get("ct_p99") is not None]
        orc = min(ok, key=lambda r: (r["ct_p99"], r["workers"], -r["depth"]))["cfg"]
        score = lambda k: dict(cfg=k, ct_p99=cell[k]["ct_p99"] / a, miss=cell[k]["miss"]) if k in cell else dict(cfg=k)
        out.append(dict(model=model, phase=ph, cond=cond, load=L, oracle=score(orc),
                        edgeadart_gpu=score(pp.polite[("gpu1", L)].key()),
                        edgeadart_none=score(pp.polite[("nominal", L)].key()),
                        typed_periodic=score(ty.polite[("lat_gpu", L)].key()),
                        typed_best_effort=score(ty.polite[("gpu1", L)].key())))
    return out


if __name__ == "__main__":
    rows, files = [], sorted(glob.glob(f"{TDIR}/*.json.gz"))
    for f in files: rows += phase_rows(f)[0]
    rts = sorted({r["rt"] for r in rows}); models = sorted({r["model"] for r in rows})
    res = dict(n_traces=len(files), models=models, runtimes=rts,
               runs={rt: len({(r["model"], r["seed"]) for r in rows if r["rt"] == rt}) for rt in rts})
    lat = lambda c: (lambda r: r["cond"] == c)
    res["primary"] = paired(rows, "edgeadart-typed", "edgeadart", "ct_p99", PERIODIC)
    res["per_cotenant"] = {c: paired(rows, "edgeadart-typed", "edgeadart", "ct_p99", PERIODIC, lat(c)) for c in ("lat_h1", "lat_h2")}
    res["per_model"] = {m: paired(rows, "edgeadart-typed", "edgeadart", "ct_p99", PERIODIC, lambda r, m=m: r["model"] == m)
                        for m in models}
    res["own_miss"] = {f"edgeadart-typed-vs-{b}:{name}": paired(rows, "edgeadart-typed", b, "miss", ph)
                       for b in ("edgeadart", "async-best", "gradient2") for name, ph in (("all", None), ("phases1-3", EARLY))}
    res["exploratory"] = {f"edgeadart-typed-pf-vs-{b}:ct_p99": paired(rows, "edgeadart-typed-pf", b, "ct_p99", PERIODIC)
                          for b in ("edgeadart-typed", "edgeadart")}
    res["exploratory"].update({f"edgeadart-typed-pf-vs-{b}:miss": paired(rows, "edgeadart-typed-pf", b, "miss")
                               for b in ("edgeadart-typed", "edgeadart")})
    res["gap_to_oracle"] = {f"{rt}:{m}": paired(rows, rt, "oracle-polite", m, PERIODIC if m == "ct_p99" else None)
                            for rt in ("edgeadart", "edgeadart-typed", "edgeadart-typed-pf") for m in ("ct_p99", "miss")}
    res["best_effort_thr"] = {f"edgeadart-typed-vs-edgeadart:{ph}": paired(rows, "edgeadart-typed", "edgeadart", "ct_thr", (ph,))
                              for ph in BEST_EFFORT}
    st = steady_rows(files)
    res["steady5"] = dict(means={rt: mean_ci(st, rt, "ct_p99") for rt in rts},
                          tests={f"{a}-vs-{b}": paired(st, a, b, "ct_p99") for a, b in
                                 (("edgeadart-typed", "edgeadart"), ("edgeadart-typed-pf", "edgeadart"),
                                  ("edgeadart-typed-pf", "edgeadart-typed"))})
    res["means"] = {rt: dict(miss=mean_ci(rows, rt, "miss"), miss_early=mean_ci(rows, rt, "miss", EARLY),
                             ct_p99=mean_ci(rows, rt, "ct_p99", PERIODIC),
                             **{f"ct_p99_{c}": mean_ci(rows, rt, "ct_p99", PERIODIC, lat(c)) for c in ("lat_h1", "lat_h2")},
                             ct_miss=mean_ci(rows, rt, "ct_miss", PERIODIC),
                             ct_thr_be=mean_ci(rows, rt, "ct_thr", BEST_EFFORT), workers=mean_ci(rows, rt, "workers"),
                             power=mean_ci(rows, rt, "power")) for rt in rts}
    res["offline"] = [o for m in models for o in offline(m, timeline_h())]

    meas = collections.defaultdict(dict)
    for rt in ("oracle-polite", "edgeadart", "edgeadart-typed", "edgeadart-typed-pf"):
        for m in models:
            for ph in PERIODIC:
                v = [r["ct_p99"] for r in rows if r["rt"] == rt and r["model"] == m and r["phase"] == ph and r.get("ct_p99") is not None]
                if v: meas[(m, ph)][rt] = float(np.mean(v))
    for o in res["offline"]: o["measured"] = meas.get((o["model"], o["phase"]), {})
    res["rows"] = rows
    out = f"{R}/heldout_summary{'_' + os.path.basename(TDIR.rstrip('/')) if len(sys.argv) > 1 else ''}.json"
    json.dump(res, open(out, "w"), indent=1)

    f2 = lambda d, s=1: f"{d['mean'] * s:6.3f} [{d['ci'][0] * s:6.3f},{d['ci'][1] * s:6.3f}]" if d else "-"
    print(f"{len(files)} traces, models {models}, runs {res['runs']}")
    print(f"{'runtime':19s} {'own miss %':>24s} {'miss ph1-3 %':>24s} {'ct p99 x alone':>24s} {'lat_h1':>8s} {'lat_h2':>8s} {'BE thr':>7s}")
    for rt in rts:
        d = res["means"][rt]
        print(f"{rt:19s} {f2(d['miss'], 100):>24s} {f2(d['miss_early'], 100):>24s} {f2(d['ct_p99']):>24s} "
              f"{d['ct_p99_lat_h1']['mean'] if d['ct_p99_lat_h1'] else float('nan'):8.3f} "
              f"{d['ct_p99_lat_h2']['mean'] if d['ct_p99_lat_h2'] else float('nan'):8.3f} "
              f"{d['ct_thr_be']['mean'] if d['ct_thr_be'] else float('nan'):7.3f}")
    show = lambda k, v: print(f"  {k:48s} " + (f"n={v['n']:3d} mean {v['mean_diff']:+.4f} median {v['median_diff']:+.4f} "
                                               f"seed CI [{v['ci_seeds'][0]:+.4f},{v['ci_seeds'][1]:+.4f}] "
                                               f"lower/higher/tie {v['lower']}/{v['higher']}/{v['ties']} p={v['p']:.2g}" if v else "-"))
    show("PRIMARY typed-vs-edgeadart:ct_p99", res["primary"])
    for grp in ("per_cotenant", "per_model", "own_miss", "exploratory", "gap_to_oracle", "best_effort_thr"):
        print(grp)
        for k, v in res[grp].items(): show(k, v)
    print("steady (jobs >= 5 s into the phase):", {rt: round(v["mean"], 3) for rt, v in res["steady5"]["means"].items() if v})
    for k, v in res["steady5"]["tests"].items(): show(k, v)
    print("offline (held-out cell: co-tenant p99 x alone / own miss %)")
    for o in res["offline"]:
        s = lambda d: f"{d['cfg']:12s} {d['ct_p99']:.3f}/{d['miss'] * 100:4.1f}" if "ct_p99" in d else f"{d['cfg']:12s}  (no cell)"
        print(f"  {o['model']:18s} ph{o['phase']} {o['cond']} L{o['load']}: oracle {s(o['oracle'])} | typed-periodic {s(o['typed_periodic'])}"
              f" | edgeadart-gpu {s(o['edgeadart_gpu'])} | edgeadart-none {s(o['edgeadart_none'])}"
              f" | measured " + " ".join(f"{k}={v:.3f}" for k, v in o["measured"].items()))
