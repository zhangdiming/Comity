import collections, glob, gzip, json, os
import numpy as np
import analyze_fixeddesign as F
from analyze_r4 import phase_rows

if __name__ == "__main__":
    choice = json.load(open(f"{F.R}/fixed_design_choice.json"))["models"]
    out = {}
    for ev, (tdir, _, metric, _, _, _, _, _, _) in F.EVALS.items():
        rows, misses = F.rows_of(tdir)
        ra, rb = F.run_means(rows, F.A, metric, F.TARGET), F.run_means(rows, F.B, metric, F.TARGET)
        res = {}
        for m in F.MODELS:
            g = lambda d: float(np.mean([v for k, v in d.items() if k[0] == m]))
            mi = lambda rt: float(np.mean([v for k, v in misses.items() if k[0] == m and k[1] == rt]))
            res[m] = dict(choice=choice[m]["choice"], typed=g(ra), fixed=g(rb), typed_miss=mi(F.A), fixed_miss=mi(F.B))
        res["all"] = {k: float(np.mean([res[m][k] for m in F.MODELS])) for k in ("typed", "fixed", "typed_miss", "fixed_miss")}
        if metric == "ct_p99":
            acc = collections.defaultdict(list)
            for f in sorted(glob.glob(os.path.join(F.HERE, tdir, "*.json.gz"))):
                rs, _ = phase_rows(f); tr = json.load(gzip.open(f))
                for r in rs:
                    if r.get("ct_miss") is not None: acc[(r["rt"], tr["phases"][r["phase"]].get("lat"))].append(r["ct_miss"])
            res["neighbour_deadline_miss"] = {f"{rt} {lat}": float(np.mean(v)) for (rt, lat), v in sorted(acc.items())}
            print("  deadline misses", {k: round(100 * v, 2) for k, v in res["neighbour_deadline_miss"].items()})
        out[ev] = res
        print(ev)
        for m, x in ((m, x) for m, x in res.items() if m != "neighbour_deadline_miss"):
            print(f"  {m:20s} {x.get('choice', ''):12s} nbr {x['typed']:.3f} vs {x['fixed']:.3f}   "
                  f"own miss {100 * x['typed_miss']:.2f}% vs {100 * x['fixed_miss']:.2f}%")
    json.dump(out, open(f"{F.R}/fixeddesign_table.json", "w"), indent=1)
