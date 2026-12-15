import collections, glob, gzip, json, os, re, sys
import numpy as np


RENAME = {"edgeadart": "edgeadart-w", "edgeadart2": "edgeadart"}


def boot_ci(x, n=10000, seed=0):

    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    m = rng.choice(x, (n, len(x))).mean(1); return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def paired(a_runs, b_runs):

    from scipy.stats import wilcoxon
    sa = {r["seed"]: r["per_phase"] for r in a_runs}; sb = {r["seed"]: r["per_phase"] for r in b_runs}
    d = [pb["miss"] - pa["miss"] for s in sorted(set(sa) & set(sb)) for pa, pb in zip(sa[s], sb[s])]
    d = np.array(d); nz = d[np.abs(d) > 1e-12]
    p = float(wilcoxon(nz).pvalue) if len(nz) >= 6 else None
    return dict(n=len(d), mean_diff=float(d.mean()), p=p, better=int((d < -1e-12).sum()), worse=int((d > 1e-12).sum()))


def load(path):
    with gzip.open(path, "rt") as f: return json.load(f)


def metrics(tr):
    recs, slo = tr["records"], tr["slo"]
    ok = np.array([r["lat"] for r in recs if not r["dropped"]]) * 1e3
    miss = np.mean([r["dropped"] or r["lat"] > slo for r in recs])
    tel = [s for s in tr["telemetry"] if s["t"] >= tr["bounds"][1][1]]
    t0, t1 = tr["bounds"][1][1], tr["duration"]
    energy = np.mean([s["power_w"] for s in tel]) * (t1 - t0)
    cpu_own = np.mean([s["cpu_own"] for s in tel])
    per_phase = []
    for ph in range(len(tr["phases"])):
        rs = [r for r in recs if r["phase"] == ph]
        o = [r["lat"] * 1e3 for r in rs if not r["dropped"]]
        per_phase.append(dict(miss=float(np.mean([r["dropped"] or r["lat"] > slo for r in rs])) if rs else None,
                              p95=float(np.percentile(o, 95)) if o else None))
    cfgs = collections.Counter(r["cfg"] for r in recs if not r["dropped"])
    return dict(n=len(recs), miss=float(miss), p50=float(np.percentile(ok, 50)), p95=float(np.percentile(ok, 95)),
                p99=float(np.percentile(ok, 99)), energy_per_req_mj=float(energy / max(len(ok), 1) * 1e3),
                power_w=float(np.mean([s["power_w"] for s in tel])), cpu_own=float(cpu_own),
                switches=tr["switches"], probes=sum(1 for e in tr["ctl_events"] if e[1] == "probe"),
                mask_counts=tr.get("mask_counts", {}), per_phase=per_phase, cfg_share=dict(cfgs.most_common()),
                ctl_ms_mean=float(np.mean(tr["ctl_cpu_ms"])) if tr.get("ctl_cpu_ms") else 0.0,
                ctl_ms_p99=float(np.percentile(tr["ctl_cpu_ms"], 99)) if tr.get("ctl_cpu_ms") else 0.0)


if __name__ == "__main__":
    tdir, out = sys.argv[1], sys.argv[2]
    groups = collections.defaultdict(list)
    for p in sorted(glob.glob(os.path.join(tdir, "*_s[0-9]*.json.gz"))):
        m = re.match(r"(.+)_([a-z\-]+)_s(\d+)\.json\.gz$", os.path.basename(p))
        if not m or m.group(1).startswith("smoke"): continue
        mt = metrics(load(p)); mt["seed"] = int(m.group(3))
        groups[(m.group(1), RENAME.get(m.group(2), m.group(2)))].append(mt)
    res = {}
    for (model, rt), ms in sorted(groups.items()):
        agg = {k: (float(np.mean([m[k] for m in ms])), float(np.std([m[k] for m in ms])))
               for k in ("miss", "p50", "p95", "p99", "energy_per_req_mj", "power_w", "cpu_own", "switches", "probes", "ctl_ms_mean", "ctl_ms_p99")}
        agg["seeds"] = len(ms); agg["miss_ci"] = boot_ci([m["miss"] for m in ms])
        agg["per_phase_miss"] = [float(np.mean([m["per_phase"][i]["miss"] for m in ms])) for i in range(len(ms[0]["per_phase"]))]
        agg["per_phase_p95"] = [float(np.mean([m["per_phase"][i]["p95"] or np.nan for m in ms])) for i in range(len(ms[0]["per_phase"]))]
        agg["cfg_share"] = ms[0]["cfg_share"]; agg["mask_counts"] = ms[0]["mask_counts"]
        res.setdefault(model, {})[rt] = agg
        print(f"{model:28s} {rt:11s} miss {agg['miss'][0]*100:5.1f}±{agg['miss'][1]*100:4.1f}%  p95 {agg['p95'][0]:6.1f}  "
              f"p99 {agg['p99'][0]:6.1f}  E/req {agg['energy_per_req_mj'][0]:6.0f} mJ  sw {agg['switches'][0]:.0f} pr {agg['probes'][0]:.0f}")

    for (model, rt), ms in sorted(groups.items()):
        for ref in ("async-nom", "async-best", "edgeadart-w"):
            if (model, ref) in groups and rt != ref and rt not in ("static",):
                res[model][rt][f"vs_{ref}"] = paired(groups[(model, ref)], ms)
    for rt in sorted({k[1] for k in groups}):
        if rt in ("static", "async-nom"): continue
        a = [r for (m, r2), ms in groups.items() if r2 == "async-nom" for r in [dict(x, seed=(m, x["seed"])) for x in ms]]
        b = [r for (m, r2), ms in groups.items() if r2 == rt for r in [dict(x, seed=(m, x["seed"])) for x in ms]]
        if a and b: res.setdefault("_pooled", {})[f"{rt}_vs_async-nom"] = paired(a, b)
    json.dump(res, open(out, "w"), indent=1)
    for k, v in res.get("_pooled", {}).items(): print("pooled", k, v)
