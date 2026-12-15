import glob, gzip, json, os
import numpy as np
import analyze_known as K
from analyze_r4 import phase_rows


def steady_rows_release(files, skip=5.0):

    out = []
    for f in files:
        tr = json.load(gzip.open(f)); m = tr["args"]["model"]
        rt, seed = os.path.basename(f)[len(m) + 1:-8].rsplit("_s", 1)
        starts = [b for p, b in tr["bounds"] if p >= 0]; ends = starts[1:] + [tr["duration"]]
        for ph, v in tr["ct_lat"].items():
            P = tr["phases"][int(ph)]
            if not P.get("gpulat"): continue
            period = 1.0 / float(P["gpulat"].split(":")[1]); lat = np.array([np.nan if x is None else x for x in v["lat_ms"]])
            d0 = ends[int(ph)] - starts[int(ph)] - (len(lat) - 0.5) * period
            x = lat[d0 + np.arange(len(lat)) * period >= skip]
            if np.isfinite(x).any():
                out.append(dict(model=m, rt=rt, seed=int(seed), phase=int(ph), cond=P.get("lat"),
                                ct_p99=float(np.nanpercentile(x, 99)) / tr["alone"][P["lat"]]["ct_p99"]))
    return out


if __name__ == "__main__":
    files = sorted(glob.glob(f"{K.TDIR}/*.json.gz")); cfgs = K.ran(files)
    st = [r for r in steady_rows_release(files) if r["rt"] in K.RTS]
    kk5, val5 = K.known(st, cfgs, steady=True); s = K.summary(st, kk5, val5)
    json.dump(s, open(f"{K.R}/known_kind_release.json", "w"), indent=1)
    lines = [f"[steady5, release times from the log] known-kind units {s['n']} ({s['sources']}); measured {s['n_measured']}"]
    for rt in ("known-kind",) + K.RTS:
        a = s["means"][rt]; lines.append(f"  {rt:19s} {a['mean']:7.3f} [{a['ci'][0]:.3f},{a['ci'][1]:.3f}]  lat_h1 "
                                         f"{s['per_cotenant']['lat_h1'][rt]['mean']:.3f} lat_h2 {s['per_cotenant']['lat_h2'][rt]['mean']:.3f}")
    lines.append("  gap to the oracle closed (from edgeadart): " + ", ".join(f"{k} {v:.0%}" for k, v in s["gap_closed"].items())
                 + f"; detection share of the known-kind gain {s['detection_share']:.0%}")
    for k, t in s["tests"].items():
        lines.append(f"  {k:36s} n={t['n']:3d} mean {t['mean_diff']:+.4f} seed CI [{t['ci_seeds'][0]:+.4f},{t['ci_seeds'][1]:+.4f}] p={t['p']:.2g}")
    open(f"{K.R}/known_kind_release.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
