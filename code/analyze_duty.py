import collections, functools, glob, gzip, json, os, sys
import numpy as np
from analyze_heldout import C, LOADS, R, paired, mean_ci
from analyze_r4 import phase_rows, boot_ci
from analyze_detect import detected
from analyze_thresholds import g_of

DUTYC = ("be_lo", "be_hi"); DUTY = (1, 3, 5, 6, 8)
RTS = ("oracle-polite", "known-kind", "edgeadart-typed", "edgeadart", "async-best")
FEAS = lambda rs: [r for r in rs if r["miss"] <= min(x["miss"] for x in rs) + 0.005 and r["miss"] <= 0.02]


@functools.lru_cache(None)
def tables(model):

    rows = [json.loads(l) for f in (f"{R}/charac2_{model}.jsonl", f"{R}/charac3_{model}.jsonl") for l in open(f)]
    duty = [json.loads(l) for l in open(f"{R}/charac6_{model}.jsonl")]
    cells = collections.defaultdict(dict)
    for r in rows + duty:
        if r["cfg"] != "alone": cells[(r["cond"], r["load"])][r["cfg"]] = r
    alone = {r["cond"]: r for r in rows + duty if r["cfg"] == "alone"}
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
        for c in DUTYC:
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
                                  ct_thr=round(r["ct_gpu_rate"] / alone[c]["ct_gpu_rate"], 3) if r.get("ct_gpu_rate") else None,
                                  read=0 if res < busy else 2 if res >= ty_res or r["gpu_load"] >= ty_tot else 1)

                def settle(s):
                    seen = []
                    while s not in seen and obs.get(s):
                        seen.append(s); s = obs[s]["read"]
                    return seen[seen.index(s):] if s in seen else seen

                ea = {0: obs[0], 1: obs[2]}
                for s in (0, 1):
                    if ea[s]: ea[s] = dict(ea[s], read=int(ea[s]["res"] >= busy))
                cyc_ea, s = [], 0
                while s not in cyc_ea and ea.get(s):
                    cyc_ea.append(s); s = ea[s]["read"]
                cyc_ea = cyc_ea[cyc_ea.index(s):] if s in cyc_ea else cyc_ea
                cyc_ty = settle(0)
                thr = lambda o, cyc: (float(np.mean([o[s]["ct_thr"] for s in cyc]))
                                      if cyc and all(o.get(s) and o[s]["ct_thr"] is not None for s in cyc) else None)
                out.append(dict(model=m, cond=c, load=L, obs=obs, from_none=cyc_ty, from_best_effort=settle(2),
                                ea_from_none=cyc_ea, thr_typed=thr(obs, cyc_ty), thr_ea=thr(ea, cyc_ea)))
    return out


def reversal(models):
    out = []
    for m in models:
        cells, alone, _ = tables(m)
        for c in DUTYC:
            for L in (0.35, 0.6):
                ok = FEAS(list(cells.get((c, L), {}).values()))
                v = {p: max((r["ct_gpu_rate"] / alone[c]["ct_gpu_rate"] for r in ok if r["placement"] == p and r.get("ct_gpu_rate")),
                            default=None) for p in ("gpur", "gpud")}
                out.append(dict(model=m, cond=c, load=L, **v))
    return out


def label_of(P):
    return P.get("be") or ("gpu1" if P.get("gpu") and not P.get("cpu") else None)


def states(files):

    acc = collections.defaultdict(collections.Counter)
    for f in files:
        tr = json.load(gzip.open(f)); m = tr["args"]["model"]
        rt = os.path.basename(f)[len(m) + 1:-8].rsplit("_s", 1)[0]
        if rt not in ("edgeadart", "edgeadart-typed"): continue
        starts = [b for p, b in tr["bounds"] if p >= 0]; ends = starts[1:] + [tr["duration"]]; det = detected(tr)
        for ph, (t0, t1) in enumerate(zip(starts, ends)):
            P = tr["phases"][ph]; cond = label_of(P)
            if cond is None: continue
            L = min(LOADS, key=lambda x: abs(x - P["rate"] / tr["phases"][0]["rate"] * 0.35))
            for t, s in det:
                if t0 <= t < t1:
                    part = "first5" if t - t0 < 5.0 else "after5"
                    acc[(rt, cond, L, part)][s[1]] += 1; acc[(rt, cond, L, "whole")][s[1]] += 1
    return {f"{rt}|{c}|{L}|{part}": {str(k): v / sum(n.values()) for k, v in sorted(n.items())} | dict(n=sum(n.values()))
            for (rt, c, L, part), n in sorted(acc.items())}


def rows_of(files):
    rows = []
    for f in files:
        tr = json.load(gzip.open(f)); rs = phase_rows(f)[0]; sat_rate = tr["phases"][0]["rate"] / 0.35
        starts = [b for p, b in tr["bounds"] if p >= 0]; ends = starts[1:] + [tr["duration"]]
        for r in rs:
            P = tr["phases"][r["phase"]]; r["load"] = r["rate"] / sat_rate; r["cond"] = P.get("be") or r["cond"]
            if P.get("be"):
                t0, t1 = starts[r["phase"]], ends[r["phase"]]
                xs = [s["ct_gpu_rate"] for s in tr["telemetry"] if t0 + 5.0 <= s["t"] < t1 and s.get("ct_gpu_rate") is not None]
                a = tr["alone"][P["be"]]["ct_gpu_rate"]; r["ct_thr5"] = float(np.mean(xs)) / a if xs else None
            if r["rt"] == "known-kind":
                L = min(LOADS, key=lambda x: abs(x - r["load"]))
                r["cfg_known"] = controller(r["model"]).polite[("gpu1" if r["cond"] in DUTYC else r["cond"], L)].key()
        rows += rs
    return rows


def known_check(rows):

    out = []
    for r in rows:
        if r["rt"] != "known-kind" or r["phase"] not in DUTY or r.get("ct_thr") is None: continue
        cells, alone, _ = tables(r["model"])
        L = min(LOADS, key=lambda x: abs(x - r["load"])); c = cells[(r["cond"], L)].get(r["cfg_known"])
        if c and c.get("ct_gpu_rate"):
            out.append(dict(seed=r["seed"], measured=r["ct_thr"], cell=c["ct_gpu_rate"] / alone[r["cond"]]["ct_gpu_rate"]))
    if not out: return None
    d = np.array([o["measured"] - o["cell"] for o in out]); by = collections.defaultdict(list)
    for o, x in zip(out, d): by[o["seed"]].append(x)
    return dict(n=len(out), mean_err=float(d.mean()), ci_seeds=boot_ci([np.mean(v) for v in by.values()]),
                mae=float(np.abs(d).mean()))


if __name__ == "__main__":
    models = ("yolo11n", "mobilenetv3_small", "efficientnet_lite0", "yolov8n", "yolo11n_seg", "deit_tiny")
    name = {0: "none", 1: "periodic", 2: "best-effort"}
    if "--predict" in sys.argv:
        models = [m for m in models if os.path.exists(f"{R}/charac6_{m}.jsonl")]
        pr = predict(models)
        with open(f"{R}/duty_predict.txt", "w") as fh:
            for p in pr:
                o = "  ".join(f"{name[s]}:{v['cfg']} res {v['res']:.2f} tot {v['tot']:.2f} thr {v['ct_thr']} -> {name[v['read']]}"
                              for s, v in p["obs"].items() if v)
                line = (f"{p['model']:18s} {p['cond']} {p['load']:.2f}  settles from none: "
                        f"{'/'.join(name[s] for s in p['from_none'])}; from best-effort: "
                        f"{'/'.join(name[s] for s in p['from_best_effort'])}\n    {o}")
                print(line); fh.write(line + "\n")
            for c in DUTYC:
                for L in (0.35, 0.6):
                    xs = [p for p in pr if p["cond"] == c and p["load"] == L]
                    tally = collections.Counter("/".join(name[s] for s in p["from_none"]) for p in xs)
                    line = f"{c} {L}: from none {dict(tally)}"; print(line); fh.write(line + "\n")


            nph = {("be_lo", 0.6): 2, ("be_hi", 0.6): 1, ("be_lo", 0.35): 1, ("be_hi", 0.35): 1}
            dd = [(p, p["thr_typed"] - p["thr_ea"]) for p in pr if p["thr_typed"] is not None and p["thr_ea"] is not None]
            for p, d in dd:
                line = (f"P3 {p['model']:18s} {p['cond']} {p['load']:.2f}  typed {p['thr_typed']:.3f} edgeadart {p['thr_ea']:.3f} "
                        f"(edgeadart settles {'/'.join(['none', 'gpu'][s] for s in p['ea_from_none'])})  diff {d:+.3f}")
                print(line); fh.write(line + "\n")
            for c in DUTYC:
                xs = [d for p, d in dd if p["cond"] == c]
                line = f"P3 {c}: typed lower in {sum(d < 0 for d in xs)}/{len(xs)} cells, mean diff {np.mean(xs):+.3f}"
                print(line); fh.write(line + "\n")
            wd = [(nph[(p["cond"], p["load"])], d) for p, d in dd]
            line = (f"P3 all: typed lower in {sum(d < 0 for _, d in dd)}/{len(dd)} cells, higher in {sum(d > 0 for _, d in dd)}; "
                    f"phase-weighted mean diff {sum(w * d for w, d in wd) / sum(w for w, _ in wd):+.3f}")
            print(line); fh.write(line + "\n")
            rv = reversal(models); both = [r for r in rv if r["gpur"] and r["gpud"]]
            line = (f"reversal: gpur higher co-tenant throughput in {sum(r['gpur'] > r['gpud'] for r in both)}/{len(both)} cells "
                    f"with both placements feasible; gpud infeasible in {sum(r['gpud'] is None and r['gpur'] is not None for r in rv)}, "
                    f"gpur infeasible in {sum(r['gpur'] is None and r['gpud'] is not None for r in rv)}")
            print(line); fh.write(line + "\n")
        sys.exit()
    tdir = next((a for a in sys.argv[1:] if not a.startswith("--")), os.path.join(os.path.dirname(R), "traces_duty"))
    files = sorted(glob.glob(f"{tdir}/*.json.gz")); rows = rows_of(files)
    models = sorted({r["model"] for r in rows}); rts = [rt for rt in RTS if any(r["rt"] == rt for r in rows)]
    sel = lambda c: (lambda r: r["cond"] == c)
    res = dict(n_traces=len(files), models=models,
               runs={rt: len({(r["model"], r["seed"]) for r in rows if r["rt"] == rt}) for rt in rts})
    res["classification"] = states(files)
    res["primary"] = paired(rows, "edgeadart-typed", "edgeadart", "ct_thr", DUTY)
    res["per_cotenant"] = {c: paired(rows, "edgeadart-typed", "edgeadart", "ct_thr", DUTY, sel(c)) for c in DUTYC}
    res["per_phase"] = {ph: paired(rows, "edgeadart-typed", "edgeadart", "ct_thr", (ph,)) for ph in DUTY}
    res["after5"] = {c: paired(rows, "edgeadart-typed", "edgeadart", "ct_thr5", DUTY, sel(c)) for c in DUTYC}
    res["known_kind"] = {f"known-kind-vs-{b}:{m}": paired(rows, "known-kind", b, m, DUTY if m != "miss" else None)
                         for b in ("edgeadart-typed", "oracle-polite", "edgeadart", "async-best") for m in ("ct_thr", "miss")}
    res["own_miss"] = {f"edgeadart-typed-vs-{b}": paired(rows, "edgeadart-typed", b, "miss")
                       for b in ("edgeadart", "async-best", "oracle-polite", "known-kind")}
    res["known_kind_cell_check"] = known_check(rows)
    res["means"] = {rt: dict(miss=mean_ci(rows, rt, "miss"), miss_duty=mean_ci(rows, rt, "miss", DUTY),
                             ct_thr=mean_ci(rows, rt, "ct_thr", DUTY),
                             **{f"ct_thr_{c}": mean_ci(rows, rt, "ct_thr", DUTY, sel(c)) for c in DUTYC},
                             **{f"ct_thr5_{c}": mean_ci(rows, rt, "ct_thr5", DUTY, sel(c)) for c in DUTYC},
                             ct_thr_gpu1=mean_ci(rows, rt, "ct_thr", (2,)), power=mean_ci(rows, rt, "power"))
                    for rt in rts}
    res["per_phase_means"] = {f"{rt}:{ph}": mean_ci(rows, rt, "ct_thr", (ph,)) for rt in rts for ph in DUTY}
    res["reversal"] = reversal(models)
    json.dump(res, open(f"{R}/duty_summary.json", "w"), indent=1)
    with open(f"{R}/duty_analysis.txt", "w") as fh:
        def w(*a):
            s = " ".join(map(str, a)); print(s); fh.write(s + "\n")
        w(f"traces {len(files)}  models {models}  runs {res['runs']}")
        w("means (seed CI): ct_thr/alone duty | be_lo | be_hi | be_lo after 5 s | be_hi after 5 s | gpu1 phase 2 | own miss %")
        f = lambda x, s=1: f"{x['mean'] * s:.3f} [{x['ci'][0] * s:.3f}, {x['ci'][1] * s:.3f}]" if x else "-"
        for rt in rts:
            mm = res["means"][rt]
            w(f"  {rt:16s} {f(mm['ct_thr'])} | {f(mm['ct_thr_be_lo'])} | {f(mm['ct_thr_be_hi'])} | {f(mm['ct_thr5_be_lo'])} | "
              f"{f(mm['ct_thr5_be_hi'])} | {f(mm['ct_thr_gpu1'])} | {f(mm['miss'], 100)}")
        t = lambda x: (f"n {x['n']} diff {x['mean_diff']:+.4f} (median {x['median_diff']:+.4f}, seed CI {x['ci_seeds'][0]:+.4f}"
                       f" {x['ci_seeds'][1]:+.4f}) lower {x['lower']}/{x['n']} p {x['p']:.2g}") if x else "-"
        w("primary typed - edgeadart:", t(res["primary"]))
        for k, v in (list(res["per_cotenant"].items()) + [(f"phase {k}", v) for k, v in res["per_phase"].items()] +
                     [(f"after5 {k}", v) for k, v in res["after5"].items()]):
            w(f"  {k}: {t(v)}")
        for k, v in list(res["known_kind"].items()) + list(res["own_miss"].items()):
            w(f"  {k}: {t(v)}")
        w("known-kind measured - cell:", res["known_kind_cell_check"])
        w("classification (GPU state shares: 0 none, 1 GPU/periodic, 2 best-effort):")
        for k, v in res["classification"].items(): w(f"  {k}: {v}")
        rv = [r for r in res["reversal"] if r["gpur"] and r["gpud"]]
        w(f"reversal: gpur higher co-tenant throughput in {sum(r['gpur'] > r['gpud'] for r in rv)}/{len(rv)} duty cells with both feasible")
