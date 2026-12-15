import collections, functools, glob, gzip, json, os, sys
import numpy as np
from analyze_heldout import C, LOADS, PERIODIC, R, paired, mean_ci, steady_rows
from analyze_r4 import phase_rows, boot_ci
from analyze_detect import detected
from analyze_thresholds import g_of

HEAVY = ("lat_h3", "lat_h4")
RTS = ("oracle-polite", "known-kind", "edgeadart-typed", "edgeadart", "async-best")
FEAS = lambda rs: [r for r in rs if r["miss"] <= min(x["miss"] for x in rs) + 0.005 and r["miss"] <= 0.02]


@functools.lru_cache(None)
def tables(model):

    rows = [json.loads(l) for f in (f"{R}/charac2_{model}.jsonl", f"{R}/charac3_{model}.jsonl") for l in open(f)]
    heavy = [json.loads(l) for l in open(f"{R}/charac5_{model}.jsonl")]
    cells = collections.defaultdict(dict)
    for r in rows + heavy:
        if r["cfg"] != "alone": cells[(r["cond"], r["load"])][r["cfg"]] = r
    alone = {r["cond"]: r for r in rows + heavy if r["cfg"] == "alone"}
    return cells, alone, g_of(rows)


@functools.lru_cache(None)
def controller(model):
    cells = tables(model)[0]
    return C.ProfilePoliteTyped({k: v for k, v in cells.items() if k[0] in C.ProfilePoliteTyped.cond.values()}, 1.0, {}, 1.0)


def predict(models):
    ty_res, ty_tot, busy = 0.36, 0.9, 0.15
    out = []
    for m in models:
        cells, alone, g = tables(m); ty = controller(m)
        for c in HEAVY:
            for L in (0.35, 0.6):
                cell = cells.get((c, L))
                if not cell: continue
                cfg = {0: ty.polite[("nominal", L)].key(), 1: ty.polite[("lat_gpu", L)].key(), 2: ty.polite[("gpu1", L)].key()}
                obs = {}
                for s, k in cfg.items():
                    r = cell.get(k)
                    if r is None: obs[s] = None; continue
                    res = r["gpu_load"] - r["rate"] * g[r["placement"]]
                    obs[s] = dict(cfg=k, res=round(res, 3), tot=round(r["gpu_load"], 3), miss=round(r["miss"], 4),
                                  ct_p99=round(r["ct_p99"] / alone[c]["ct_p99"], 3) if r.get("ct_p99") else None,
                                  read=0 if res < busy else 2 if res >= ty_res or r["gpu_load"] >= ty_tot else 1)

                def settle(s):
                    seen = []
                    while s not in seen and obs.get(s):
                        seen.append(s); s = obs[s]["read"]
                    return seen[seen.index(s):] if s in seen else seen
                out.append(dict(model=m, cond=c, load=L, obs=obs, from_none=settle(0), from_best_effort=settle(2)))
    return out


def states(files):

    acc = collections.defaultdict(collections.Counter)
    for f in files:
        tr = json.load(gzip.open(f)); m = tr["args"]["model"]
        rt = os.path.basename(f)[len(m) + 1:-8].rsplit("_s", 1)[0]
        if rt not in ("edgeadart", "edgeadart-typed"): continue
        starts = [b for p, b in tr["bounds"] if p >= 0]; ends = starts[1:] + [tr["duration"]]; det = detected(tr)
        for ph, (t0, t1) in enumerate(zip(starts, ends)):
            P = tr["phases"][ph]; cond = P.get("lat") or ("gpu1" if P.get("gpu") and not P.get("cpu") else None)
            if cond is None: continue
            L = min(LOADS, key=lambda x: abs(x - P["rate"] / tr["phases"][0]["rate"] * 0.35))
            for t, s in det:
                if t0 <= t < t1:
                    part = "first5" if t - t0 < 5.0 else "after5"
                    acc[(rt, cond, L, part)][s[1]] += 1; acc[(rt, cond, L, "whole")][s[1]] += 1
    return {f"{rt}|{c}|{L}|{part}": {str(k): v / sum(n.values()) for k, v in sorted(n.items())} | dict(n=sum(n.values()))
            for (rt, c, L, part), n in sorted(acc.items())}


def known_check(rows):

    out = []
    for r in rows:
        if r["rt"] != "known-kind" or r["phase"] not in PERIODIC or r.get("ct_p99") is None: continue
        cells, alone, _ = tables(r["model"])
        L = min(LOADS, key=lambda x: abs(x - r["load"])); cfg = r["cfg_known"]; c = cells[(r["cond"], L)].get(cfg)
        if c and c.get("ct_p99"):
            out.append(dict(model=r["model"], seed=r["seed"], phase=r["phase"], measured=r["ct_p99"],
                            cell=c["ct_p99"] / alone[r["cond"]]["ct_p99"]))
    if not out: return None
    d = np.array([o["measured"] - o["cell"] for o in out]); by = collections.defaultdict(list)
    for o, x in zip(out, d): by[o["seed"]].append(x)
    return dict(n=len(out), mean_err=float(d.mean()), ci_seeds=boot_ci([np.mean(v) for v in by.values()]),
                mae=float(np.abs(d).mean()))


def reversal(models):
    out = []
    for m in models:
        cells, alone, _ = tables(m)
        for c in HEAVY:
            for L in (0.35, 0.6):
                ok = FEAS(list(cells.get((c, L), {}).values()))
                v = {p: min((r["ct_p99"] for r in ok if r["placement"] == p and r.get("ct_p99")), default=None)
                     for p in ("gpur", "gpud")}
                out.append(dict(model=m, cond=c, load=L, **v))
    return out


if __name__ == "__main__":
    models = ("yolo11n", "mobilenetv3_small", "efficientnet_lite0", "yolov8n", "yolo11n_seg", "deit_tiny")
    if "--predict" in sys.argv:
        models = [m for m in models if os.path.exists(f"{R}/charac5_{m}.jsonl")]
        pr = predict(models); name = {0: "none", 1: "periodic", 2: "best-effort"}
        with open(f"{R}/heavy_predict.txt", "w") as fh:
            for p in pr:
                o = "  ".join(f"{name[s]}:{v['cfg']} res {v['res']:.2f} tot {v['tot']:.2f} -> {name[v['read']]}"
                              for s, v in p["obs"].items() if v)
                line = (f"{p['model']:18s} {p['cond']} {p['load']:.2f}  settles from none: "
                        f"{'/'.join(name[s] for s in p['from_none'])}; from best-effort: "
                        f"{'/'.join(name[s] for s in p['from_best_effort'])}\n    {o}")
                print(line); fh.write(line + "\n")
            for c in HEAVY:
                for L in (0.35, 0.6):
                    xs = [p for p in pr if p["cond"] == c and p["load"] == L]
                    tally = collections.Counter("/".join(name[s] for s in p["from_none"]) for p in xs)
                    line = f"{c} {L}: from none {dict(tally)}"; print(line); fh.write(line + "\n")
            rv = reversal(models); both = [r for r in rv if r["gpur"] and r["gpud"]]
            line = (f"reversal: gpud lower co-tenant p99 in {sum(r['gpud'] < r['gpur'] for r in both)}/{len(both)} cells "
                    f"with both placements feasible; gpud infeasible in {sum(r['gpud'] is None and r['gpur'] is not None for r in rv)}, "
                    f"gpur infeasible in {sum(r['gpur'] is None and r['gpud'] is not None for r in rv)}")
            print(line); fh.write(line + "\n")
        sys.exit()
    tdir = next((a for a in sys.argv[1:] if not a.startswith("--")), os.path.join(os.path.dirname(R), "traces_heavy"))
    files = sorted(glob.glob(f"{tdir}/*.json.gz")); rows = []
    for f in files:
        tr = json.load(gzip.open(f)); rs = phase_rows(f)[0]; sat_rate = tr["phases"][0]["rate"] / 0.35
        for r in rs:
            r["load"] = r["rate"] / sat_rate
            if r["rt"] == "known-kind":
                ty = controller(r["model"]); L = min(LOADS, key=lambda x: abs(x - r["load"]))
                r["cfg_known"] = ty.polite[("lat_gpu" if r["cond"] in HEAVY else r["cond"], L)].key()
        rows += rs
    models = sorted({r["model"] for r in rows}); rts = [rt for rt in RTS if any(r["rt"] == rt for r in rows)]
    sel = lambda c: (lambda r: r["cond"] == c)
    res = dict(n_traces=len(files), models=models, runs={rt: len({(r["model"], r["seed"]) for r in rows if r["rt"] == rt})
                                                         for rt in rts})
    res["classification"] = states(files)
    res["primary"] = paired(rows, "edgeadart-typed", "edgeadart", "ct_p99", PERIODIC)
    res["per_cotenant"] = {c: paired(rows, "edgeadart-typed", "edgeadart", "ct_p99", PERIODIC, sel(c)) for c in HEAVY}
    res["per_phase"] = {ph: paired(rows, "edgeadart-typed", "edgeadart", "ct_p99", (ph,)) for ph in PERIODIC}
    res["known_kind"] = {f"known-kind-vs-{b}:{m}": paired(rows, "known-kind", b, m, PERIODIC if m != "miss" else None)
                         for b in ("edgeadart-typed", "oracle-polite", "edgeadart", "async-best")
                         for m in ("ct_p99", "ct_miss", "miss")}
    res["known_kind_per_cotenant"] = {f"known-kind-vs-{b}:{c}": paired(rows, "known-kind", b, "ct_p99", PERIODIC, sel(c))
                                      for b in ("edgeadart-typed", "oracle-polite") for c in HEAVY}
    res["own_miss"] = {f"edgeadart-typed-vs-{b}": paired(rows, "edgeadart-typed", b, "miss")
                       for b in ("edgeadart", "async-best", "oracle-polite", "known-kind")}
    res["known_kind_cell_check"] = known_check(rows)
    st = steady_rows(files)
    res["steady5"] = dict(means={rt: mean_ci(st, rt, "ct_p99") for rt in rts},
                          tests={f"{a}-vs-{b}": paired(st, a, b, "ct_p99") for a, b in
                                 (("edgeadart-typed", "edgeadart"), ("known-kind", "edgeadart-typed"),
                                  ("known-kind", "oracle-polite"))})
    res["means"] = {rt: dict(miss=mean_ci(rows, rt, "miss"), miss_periodic=mean_ci(rows, rt, "miss", PERIODIC),
                             ct_p99=mean_ci(rows, rt, "ct_p99", PERIODIC), ct_miss=mean_ci(rows, rt, "ct_miss", PERIODIC),
                             ct_p99_ms=mean_ci(rows, rt, "ct_p99_ms", PERIODIC),
                             **{f"ct_p99_{c}": mean_ci(rows, rt, "ct_p99", PERIODIC, sel(c)) for c in HEAVY},
                             **{f"ct_miss_{c}": mean_ci(rows, rt, "ct_miss", PERIODIC, sel(c)) for c in HEAVY},
                             power=mean_ci(rows, rt, "power"))
                    for rt in rts}
    res["per_phase_means"] = {f"{rt}:{ph}": mean_ci(rows, rt, "ct_p99", (ph,)) for rt in rts for ph in PERIODIC}
    res["reversal"] = reversal(models)
    json.dump(res, open(f"{R}/heavy_summary.json", "w"), indent=1)
    with open(f"{R}/heavy_analysis.txt", "w") as fh:
        def w(*a):
            s = " ".join(map(str, a)); print(s); fh.write(s + "\n")
        w(f"traces {len(files)}  models {models}  runs {res['runs']}")
        w("means (seed CI): ct_p99/alone periodic | lat_h3 | lat_h4 | ct deadline miss % | own miss %")
        f = lambda x, s=1: f"{x['mean'] * s:.3f} [{x['ci'][0] * s:.3f}, {x['ci'][1] * s:.3f}]" if x else "-"
        for rt in rts:
            mm = res["means"][rt]
            w(f"  {rt:16s} {f(mm['ct_p99'])} | {f(mm['ct_p99_lat_h3'])} | {f(mm['ct_p99_lat_h4'])} | "
              f"{f(mm['ct_miss'], 100)} | {f(mm['miss'], 100)}")
        t = lambda x: (f"n {x['n']} diff {x['mean_diff']:+.4f} (median {x['median_diff']:+.4f}, seed CI {x['ci_seeds'][0]:+.4f}"
                       f" {x['ci_seeds'][1]:+.4f}) lower {x['lower']}/{x['n']} p {x['p']:.2g}") if x else "-"
        w("primary typed - edgeadart:", t(res["primary"]))
        for k, v in list(res["per_cotenant"].items()) + [(f"phase {k}", v) for k, v in res["per_phase"].items()]:
            w(f"  {k}: {t(v)}")
        for k, v in list(res["known_kind"].items()) + list(res["known_kind_per_cotenant"].items()) + list(res["own_miss"].items()):
            w(f"  {k}: {t(v)}")
        w("steady5 means:", {k: round(v["mean"], 3) for k, v in res["steady5"]["means"].items() if v})
        for k, v in res["steady5"]["tests"].items(): w(f"  steady5 {k}: {t(v)}")
        w("known-kind measured - cell:", res["known_kind_cell_check"])
        w("classification (GPU state shares: 0 none, 1 GPU/periodic, 2 best-effort):")
        for k, v in res["classification"].items(): w(f"  {k}: {v}")
        rv = [r for r in res["reversal"] if r["gpur"] and r["gpud"]]
        w(f"reversal: gpud lower p99 in {sum(r['gpud'] < r['gpur'] for r in rv)}/{len(rv)} heavy cells with both feasible")
