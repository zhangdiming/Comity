import argparse, collections, glob, gzip, json, os
import numpy as np
from analyze_r4 import phase_rows

HERE = os.path.dirname(os.path.abspath(__file__))
TIMELINES = {"main": "traces_r4", "heldout": "traces_heldout", "heavy": "traces_heavy",
             "heldout_later": "traces_fd_heldout", "heavy_later": "traces_fd_heavy"}


def jobs(path):

    tr = json.load(gzip.open(path)); out = {}
    for k, v in tr.get("ct_lat", {}).items():
        ph = int(k); P = tr["phases"][ph]; kind = v["kind"]
        lat = np.array([np.nan if x is None else x for x in v["lat_ms"]])
        if not np.isfinite(lat).any(): continue
        period = 1e3 / float((P.get("gpulat") or "x:1").split(":")[1] if kind == "gpu" else (P.get("cpulat") or "1:x").split(":")[0])
        out[ph] = (int(np.sum(np.isnan(lat) | (np.nan_to_num(lat, nan=1e9) > period))), int(len(lat)))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--json", default="results/deadline_timelines_exploratory.json")
    a = ap.parse_args()
    out = {"note": "exploratory, not in any plan, run after the registered analyses (revision r22, review C061); "
                   "late = latency above the neighbour's period or skipped; phase_equal = mean over (model, seed, phase) "
                   "units, job_pooled = late jobs / jobs"}
    for tl, tdir in TIMELINES.items():
        files = sorted(glob.glob(os.path.join(HERE, tdir, "*.json.gz")))
        if not files: continue
        units = collections.defaultdict(list); late = collections.Counter(); total = collections.Counter()
        for f in files:
            rows, _ = phase_rows(f); j = jobs(f)
            for r in rows:
                if r.get("ct_miss") is None: continue
                key = (r["cond"], r["rt"])
                units[key].append((r["model"], r["ct_miss"]))
                l, n = j[r["phase"]]; late[key] += l; total[key] += n
        res = {}
        for (cond, rt), u in sorted(units.items()):
            pm = collections.defaultdict(list)
            for m, x in u: pm[m].append(x)
            pmm = {m: float(np.mean(x)) for m, x in pm.items()}
            worst = max(pmm, key=pmm.get)
            res.setdefault(cond, {})[rt] = dict(units=len(u), jobs=total[(cond, rt)], late=late[(cond, rt)],
                                                phase_equal=float(np.mean([x for _, x in u])),
                                                job_pooled=late[(cond, rt)] / total[(cond, rt)],
                                                worst_model=worst, worst_model_phase_equal=pmm[worst])

        allk = collections.defaultdict(list); al = collections.Counter(); at = collections.Counter()
        for (cond, rt), u in units.items():
            if cond == "lat_cpu": continue
            allk[rt] += [x for _, x in u]; al[rt] += late[(cond, rt)]; at[rt] += total[(cond, rt)]
        res["all_periodic_gpu"] = {rt: dict(units=len(x), phase_equal=float(np.mean(x)), job_pooled=al[rt] / at[rt])
                                   for rt, x in sorted(allk.items())}
        out[tl] = res
        for cond, v in res.items():
            pe = [s["phase_equal"] for s in v.values()]; jp = [s["job_pooled"] for s in v.values()]
            print(f"{tl:14s} {cond:16s} phase-equal {100 * min(pe):.3f}-{100 * max(pe):.3f}%  "
                  f"job-pooled {100 * min(jp):.3f}-{100 * max(jp):.3f}%  runtimes {len(v)}")
            for rt, s in v.items():
                if "worst_model" in s:
                    print(f"    {rt:18s} {100 * s['phase_equal']:.3f}% / {100 * s['job_pooled']:.3f}%  worst "
                          f"{s['worst_model']} {100 * s['worst_model_phase_equal']:.2f}%  units {s['units']} jobs {s['jobs']}")
    json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
