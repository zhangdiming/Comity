import collections, glob, gzip, json, os
import numpy as np
import analyze_fixeddesign as F
from analyze_r4 import phase_rows

NEW = os.path.join(F.R, "alone_r3922.jsonl")
LATS = ("lat_h1", "lat_h2", "lat_h3", "lat_h4")
BE = ("be_lo", "be_hi")


def new_alone():
    by = collections.defaultdict(list)
    for l in open(NEW):
        r = json.loads(l); by[(r["model"], r["cond"])].append(r)
    out = {}
    for k, rs in by.items():
        out[k] = {f: float(np.mean([r[f] for r in rs if r.get(f) is not None]))
                  for f in ("ct_p99", "ct_p50", "ct_mean", "ct_miss", "ct_gpu_rate", "ct_cpu_rate", "gpu_load", "gpu_mhz")
                  if any(r.get(f) is not None for r in rs)}
        out[k]["reps"] = len(rs)
        for f in ("ct_p99", "ct_gpu_rate"):
            v = [r[f] for r in rs if r.get(f) is not None]
            if len(v) > 1: out[k][f + "_range"] = [float(min(v)), float(max(v))]
    return out


def cond_key(cond):

    if cond in LATS or cond in ("gpu1", "cpu4gpu1"): return cond
    if cond.startswith("gpu") and cond.count(":") == 2: return {"0.25": "be_lo", "0.45": "be_hi"}[cond.rsplit(":", 1)[1]]
    return None


def renorm(path, NA):

    tr = json.load(gzip.open(path)); rows, _ = phase_rows(path)
    model = tr["args"]["model"]; alone = tr.get("alone", {})
    starts = [b for p, b in tr["bounds"] if p >= 0]; ends = starts[1:] + [tr["duration"]]
    out = []
    for row, (t0, t1) in zip(rows, zip(starts, ends)):
        P = tr["phases"][row["phase"]]; key = cond_key(row["cond"]); r = dict(row, nbr=key)
        if row.get("ct_p99_ms") is not None and key in LATS:
            r["ct_p99_old"] = row["ct_p99"]; r["ct_p99"] = row["ct_p99_ms"] / NA[(model, key)]["ct_p99"]
        if row.get("ct_thr") is not None and key:
            tel = [s for s in tr["telemetry"] if t0 + 1.0 <= s["t"] < t1]; old, new = [], []
            for kind in ("cpu", "gpu"):
                a = alone.get(row["cond"], {}).get(f"ct_{kind}_rate"); b = NA[(model, key)].get(f"ct_{kind}_rate")
                xs = [s[f"ct_{kind}_rate"] for s in tel if s.get(f"ct_{kind}_rate") is not None]
                if P.get(kind) and a and xs: old.append(np.mean(xs) / a); new.append(np.mean(xs) / b)
            assert abs(float(np.mean(old)) - row["ct_thr"]) < 1e-9, (path, row["phase"])
            r["ct_thr_old"] = row["ct_thr"]; r["ct_thr"] = float(np.mean(new))
        out.append(r)
    return out, tr


if __name__ == "__main__":
    NA = new_alone(); res = {"alone": {}, "renormalized": {}}
    old_by = collections.defaultdict(dict)
    rows_all, misses_all = {}, {}
    for ev, (tdir, _, metric, sign, *_rest) in F.EVALS.items():
        rows = []
        for f in sorted(glob.glob(os.path.join(F.HERE, tdir, "*.json.gz"))):
            rs, tr = renorm(f, NA); rows += rs; model = tr["args"]["model"]; alone = tr["alone"]
            for r in rs:
                k = r["nbr"]
                if k and k not in old_by[model]: old_by[model][k] = alone[r["cond"]]
        rows_all[ev] = rows

    for k in ("gpu1", "cpu4gpu1") + LATS + tuple(BE):
        f = "ct_p99" if k in LATS else "ct_gpu_rate"
        per = {m: dict(old=old_by[m][k].get(f), new=NA[(m, k)][f], new_range=NA[(m, k)].get(f + "_range"))
               for m in F.MODELS if k in old_by[m] and (m, k) in NA}
        e = dict(metric=f, per_model=per, old_mean=float(np.mean([v["old"] for v in per.values()])),
                 new_mean=float(np.mean([v["new"] for v in per.values()])))
        e["new_over_old"] = e["new_mean"] / e["old_mean"]
        if k in LATS:
            e["old_ct_miss"] = float(np.mean([old_by[m][k].get("ct_miss", 0) for m in per]))
            e["new_ct_miss"] = float(np.mean([NA[(m, k)].get("ct_miss", 0) for m in per]))
            e["old_p50"] = float(np.mean([old_by[m][k]["ct_p50"] for m in per])); e["new_p50"] = float(np.mean([NA[(m, k)]["ct_p50"] for m in per]))
        if k == "cpu4gpu1":
            e["old_cpu_rate"] = float(np.mean([old_by[m][k]["ct_cpu_rate"] for m in per]))
            e["new_cpu_rate"] = float(np.mean([NA[(m, k)]["ct_cpu_rate"] for m in per]))
        res["alone"][k] = e
        print(f"{k:9s} {f:12s} old {e['old_mean']:.3f} new {e['new_mean']:.3f} new/old {e['new_over_old']:.3f}"
              + (f"  alone deadline miss old {100 * e['old_ct_miss']:.2f}% new {100 * e['new_ct_miss']:.2f}%" if k in LATS else ""))

    prim = []
    for ev, (tdir, _, metric, sign, _, _, reg, _, _) in F.EVALS.items():
        rows = rows_all[ev]
        ra, rb = F.run_means(rows, F.A, metric, F.TARGET), F.run_means(rows, F.B, metric, F.TARGET)
        oa = F.run_means([dict(r, **{metric: r.get(metric + "_old")}) for r in rows], F.A, metric, F.TARGET)
        e = dict(primary=F.compare_runs(ra, rb), per_model=F.per_model(ra, rb),
                 typed_old_alone=float(np.mean(list(oa.values()))))
        if metric == "ct_p99":
            e["best_effort_phases"] = F.compare_runs(F.run_means(rows, F.A, "ct_thr", F.BEST_EFFORT),
                                                     F.run_means(rows, F.B, "ct_thr", F.BEST_EFFORT))
        rr, _ = F.rows_of_registered(reg)
        e["registered_typed"] = float(np.mean(list(F.run_means(rr, F.A, metric, F.TARGET).values())))
        e["typed_new_alone"] = e["primary"]["mean_a"]
        res["renormalized"][ev] = e; prim.append(e["primary"]["p"])
    for ev, p in zip(F.EVALS, F.holm(prim)): res["renormalized"][ev]["primary"]["p_holm"] = p
    for ev, e in res["renormalized"].items():
        p = e["primary"]
        print(f"{ev:8s} typed {p['mean_a']:.3f} fixed {p['mean_b']:.3f} diff {p['mean_diff']:+.4f} ci "
              f"[{p['ci'][0]:+.4f}, {p['ci'][1]:+.4f}] p {p['p']:.2g} p_holm {p['p_holm']:.2g} | typed: registered "
              f"{e['registered_typed']:.3f}, this session old alone {e['typed_old_alone']:.3f}, new alone {e['typed_new_alone']:.3f}")
    json.dump(res, open(os.path.join(F.R, "alone_r3922_exploratory.json"), "w"), indent=1)
