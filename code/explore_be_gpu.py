import glob, gzip, json, os
import numpy as np
import analyze_fixeddesign as F
from analyze_r4 import phase_rows
from analyze_heldout import paired

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results")
MODELS = F.MODELS
BE = (2, 7)
RTS = ("async-best", "edgeadart", "edgeadart-typed", "oracle-polite", "known-kind")
EVALS = {"heldout": ("traces_heldout", "traces_fd_heldout"), "heavy": ("traces_heavy", "traces_fd_heavy")}


def rows_kind(path):

    rows, _ = phase_rows(path)
    tr = json.load(gzip.open(path))
    starts = [b for p, b in tr["bounds"] if p >= 0]; ends = starts[1:] + [tr["duration"]]
    alone = tr.get("alone", {})
    for row in rows:
        ph = row["phase"]; t0, t1 = starts[ph], ends[ph]; P = tr["phases"][ph]
        tel = [s for s in tr["telemetry"] if t0 + 1.0 <= s["t"] < t1]
        rel = {}
        for kind in ("cpu", "gpu"):
            a = alone.get(row["cond"], {}).get(f"ct_{kind}_rate")
            xs = [s[f"ct_{kind}_rate"] for s in tel if s.get(f"ct_{kind}_rate") is not None]
            if P.get(kind) and a and xs: rel[kind] = float(np.mean(xs) / a)
        row["ct_gpu_thr"], row["ct_cpu_thr"] = rel.get("gpu"), rel.get("cpu")
        if row.get("ct_thr") is not None:
            assert abs(float(np.mean(list(rel.values()))) - row["ct_thr"]) < 1e-12, (path, ph)
    return rows


def load(tdir):
    rows = []
    for f in sorted(glob.glob(os.path.join(HERE, tdir, "*.json.gz"))): rows += rows_kind(f)
    return rows


def model_mean(rows, rt, m, phases=BE):

    per = []
    for mod in MODELS:
        xs = [r[m] for r in rows if r["rt"] == rt and r["model"] == mod and r.get(m) is not None and r["phase"] in phases]
        if not xs: return None
        per.append(np.mean(xs))
    return float(np.mean(per))


if __name__ == "__main__":
    fp = json.load(open(f"{R}/fixed_polite_exploratory.json"))
    out = {"note": "exploratory (revision r14, review C037), not in any plan, run after the registered analyses; "
                   "ct_gpu_thr: the best-effort GPU co-tenant's throughput relative to alone, ct_thr: the registered mean "
                   "over the co-tenants present (phase 7 adds cpu4)"}
    for ev, (reg, fd) in EVALS.items():
        e = {}
        rows = load(reg)
        e["registered"] = {rt: dict(ct_thr=model_mean(rows, rt, "ct_thr"), ct_gpu_thr=model_mean(rows, rt, "ct_gpu_thr"),
                                    ct_gpu_thr_phase2=model_mean(rows, rt, "ct_gpu_thr", (2,)),
                                    ct_gpu_thr_phase7=model_mean(rows, rt, "ct_gpu_thr", (7,)),
                                    ct_cpu_thr_phase7=model_mean(rows, rt, "ct_cpu_thr", (7,)))
                           for rt in RTS if any(r["rt"] == rt for r in rows)}

        pooled = fp[ev]["pooled"]
        assert abs(pooled["async-best_measured"]["be_thr"] - e["registered"]["async-best"]["ct_thr"]) < 1e-9
        cells = {k: pooled[k]["be_thr"] for k in ("async_best_cells", "fixed_polite_0.02_cells", "fixed_polite_0.005_cells")}
        err = cells["async_best_cells"] - e["registered"]["async-best"]["ct_gpu_thr"]
        e["cells"] = cells
        e["async_best_cell_error_gpu"] = err
        e["async_best_cell_error_mixed"] = pooled["async_best_cell_error_be_thr"]
        e["fixed_polite_corrected"] = {k: v - err for k, v in cells.items() if k.startswith("fixed_polite")}
        if ev == "heldout":
            e["kind_aware_vs_kind_blind"] = {f"phase{ph}:{m}": paired(rows, "edgeadart-typed", "edgeadart", m, (ph,))
                                             for ph in BE for m in ("ct_thr", "ct_gpu_thr")}

            e["kind_aware_vs_kind_blind"].update({f"phases2+7:{m}": paired(rows, "edgeadart-typed", "edgeadart", m, BE)
                                                  for m in ("ct_thr", "ct_gpu_thr")})

            sec = json.load(open(f"{R}/stats_review.json"))["heldout"]["secondary"]
            ps = {k: v["p"] for k, v in sec.items()}
            k_thr = "edgeadart-typed-vs-edgeadart:ct_thr"
            assert abs(ps[k_thr] - e["kind_aware_vs_kind_blind"]["phases2+7:ct_thr"]["p"]) < 1e-12
            ps[k_thr] = e["kind_aware_vs_kind_blind"]["phases2+7:ct_gpu_thr"]["p"]
            e["heldout_secondary_holm"] = dict(registered={k: v["p_holm"] for k, v in sec.items()},
                                               gpu_only=dict(zip(ps, F.holm(list(ps.values())))))
        rows = load(fd)
        e["fixed_design"] = {m: F.compare_runs(F.run_means(rows, F.A, m, BE), F.run_means(rows, F.B, m, BE))
                             for m in ("ct_thr", "ct_gpu_thr")}
        out[ev] = e
        print(f"== {ev}")
        for rt, v in e["registered"].items():
            print(f"  {rt:16s} mixed {v['ct_thr']:.3f}  gpu {v['ct_gpu_thr']:.4f}  (phase 2 {v['ct_gpu_thr_phase2']:.3f}, "
                  f"phase 7 {v['ct_gpu_thr_phase7']:.3f}, cpu4 in phase 7 {v['ct_cpu_thr_phase7']:.3f})")
        print(f"  cells {', '.join(f'{k} {v:.3f}' for k, v in cells.items())}")
        print(f"  async-best cell error: gpu {err:+.4f}, mixed {e['async_best_cell_error_mixed']:+.4f}")
        print(f"  fixed-polite corrected {', '.join(f'{k} {v:.3f}' for k, v in e['fixed_polite_corrected'].items())}")
        for m, c in e["fixed_design"].items():
            print(f"  fixed-design {m:10s} typed {c['mean_a']:.4f}  fixed {c['mean_b']:.4f}  diff {c['mean_diff']:+.4f} "
                  f"ci {c['ci'][0]:+.4f}..{c['ci'][1]:+.4f}  typed lower {c['lower']}/{c['n']}  p {c['p']:.2g}")
        for k, v in e.get("heldout_secondary_holm", {}).get("gpu_only", {}).items():
            print(f"  held-out secondary Holm {k:45s} {e['heldout_secondary_holm']['registered'][k]:.4f} -> {v:.4f}")
        for k, c in e.get("kind_aware_vs_kind_blind", {}).items():
            print(f"  kind-aware - kind-blind {k:16s} diff {c['mean_diff']:+.4f}  lower {c['lower']}/{c['n']}  p {c['p']:.3f}")
    json.dump(out, open(f"{R}/be_gpu_exploratory.json", "w"), indent=1)
