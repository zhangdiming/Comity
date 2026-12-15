import collections, json, os
import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

if __name__ == "__main__":
    rows = json.load(open(os.path.join(R, "rows_traces_heavy.json")))
    rows = rows["rows"] if isinstance(rows, dict) else rows
    phases = sorted({r["phase"] for r in rows if r.get("cond") == "lat_h4"})
    out = {"note": "exploratory, not in any plan", "lat_h4_phases": phases}
    for rt in ("known-kind", "edgeadart-typed"):
        out[rt] = {}
        for p in phases:
            per = collections.defaultdict(list)
            for r in rows:
                if r["rt"] == rt and r["phase"] == p and r["miss"] is not None: per[r["model"]].append(r["miss"])
            mm = {m: 100 * float(np.mean(v)) for m, v in sorted(per.items())}
            out[rt][p] = dict(mean_over_models=float(np.mean(list(mm.values()))), per_model=mm)
            print(f"{rt:16s} phase {p}: mean over models {out[rt][p]['mean_over_models']:.2f}%  "
                  + "  ".join(f"{m} {v:.2f}%" for m, v in mm.items()))
    json.dump(out, open(os.path.join(R, "heavy_phase_exploratory.json"), "w"), indent=1)
