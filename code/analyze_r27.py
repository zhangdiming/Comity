import collections, json, os
import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")

ADMITTED7 = ("mobilenetv3_small", "efficientnet_lite0", "deit_tiny", "yolov8n", "yolo11n", "yolov8s", "yolo11s")
SEG2 = ("yolo11n_seg", "yolov8n_seg")
ALL9 = ADMITTED7 + SEG2


def wtest(diff, alt="less"):
    diff = np.asarray(diff, dtype=float)
    nz = diff[diff != 0]
    if len(nz) == 0:
        return 1.0
    return float(wilcoxon(diff, alternative=alt, zero_method="wilcox", method="auto").pvalue)


def holm(pvals):
    idx = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, i in enumerate(idx):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def analyze_timeline(calib):
    path = os.path.join(R, "r27_tl_stats.jsonl")
    if not os.path.exists(path):
        return None
    by_mrs = {}
    for line in open(path):
        r = json.loads(line)
        by_mrs[(r["model"], r["rt"], r["seed"])] = r
    seeds = sorted({s for (_, _, s) in by_mrs})


    pairs7 = [(m, s) for m in ADMITTED7 for s in seeds if (m, "fixed-no-yield", s) in by_mrs and (m, "comity-full", s) in by_mrs]
    d15_no = np.array([100 * by_mrs[(m, "fixed-no-yield", s)]["dmiss15_mean"] for m, s in pairs7])
    d15_cf = np.array([100 * by_mrs[(m, "comity-full", s)]["dmiss15_mean"] for m, s in pairs7])
    m_no = np.array([100 * by_mrs[(m, "fixed-no-yield", s)]["miss"] for m, s in pairs7])
    m_cf = np.array([100 * by_mrs[(m, "comity-full", s)]["miss"] for m, s in pairs7])
    r99_no = np.array([by_mrs[(m, "fixed-no-yield", s)]["r99_mean"] for m, s in pairs7])
    r99_cf = np.array([by_mrs[(m, "comity-full", s)]["r99_mean"] for m, s in pairs7])


    pairs9 = [(m, s) for m in ALL9 for s in seeds if (m, "fixed-no-yield", s) in by_mrs and (m, "comity-full", s) in by_mrs]
    pol_no_d15 = np.array([100 * by_mrs[(m, "fixed-no-yield", s)]["dmiss15_mean"] for m, s in pairs9])
    pol_chk_d15 = np.array([100 * by_mrs[(m, "comity-full" if m in ADMITTED7 else "fixed-no-yield", s)]["dmiss15_mean"] for m, s in pairs9])
    pol_all_d15 = np.array([100 * by_mrs[(m, "comity-full", s)]["dmiss15_mean"] for m, s in pairs9])
    pol_gp90_d15 = np.array([100 * by_mrs[(m, "comity-Gp90" if m in SEG2 else "comity-full", s)]["dmiss15_mean"]
                             for m, s in pairs9 if (m not in SEG2 or (m, "comity-Gp90", s) in by_mrs)])
    pol_no_r99 = np.array([by_mrs[(m, "fixed-no-yield", s)]["r99_mean"] for m, s in pairs9])
    pol_chk_r99 = np.array([by_mrs[(m, "comity-full" if m in ADMITTED7 else "fixed-no-yield", s)]["r99_mean"] for m, s in pairs9])
    pol_all_r99 = np.array([by_mrs[(m, "comity-full", s)]["r99_mean"] for m, s in pairs9])
    pol_gp90_r99 = np.array([by_mrs[(m, "comity-Gp90" if m in SEG2 else "comity-full", s)]["r99_mean"]
                             for m, s in pairs9 if (m not in SEG2 or (m, "comity-Gp90", s) in by_mrs)])
    pol_no_m = np.array([100 * by_mrs[(m, "fixed-no-yield", s)]["miss"] for m, s in pairs9])
    pol_chk_m = np.array([100 * by_mrs[(m, "comity-full" if m in ADMITTED7 else "fixed-no-yield", s)]["miss"] for m, s in pairs9])
    pol_all_m = np.array([100 * by_mrs[(m, "comity-full", s)]["miss"] for m, s in pairs9])
    pol_gp90_m = np.array([100 * by_mrs[(m, "comity-Gp90" if m in SEG2 else "comity-full", s)]["miss"]
                           for m, s in pairs9 if (m not in SEG2 or (m, "comity-Gp90", s) in by_mrs)])

    p_h1 = wtest(d15_cf - d15_no, "less")
    p_h2 = wtest((m_cf - m_no) - 1.0, "less")
    p_h3 = wtest(pol_chk_d15 - pol_no_d15, "less")
    p_holm = holm([p_h1, p_h2, p_h3])


    ph_no, ph_cf, ph_r99_no, ph_r99_cf = [], [], [], []
    for m, s in pairs7:
        p0 = by_mrs[(m, "fixed-no-yield", s)]["per_phase"]
        p1 = by_mrs[(m, "comity-full", s)]["per_phase"]
        for k in sorted(set(p0) & set(p1)):
            ph_no.append(100 * p0[k]["dmiss15"]); ph_cf.append(100 * p1[k]["dmiss15"])
            ph_r99_no.append(p0[k]["r99"]); ph_r99_cf.append(p1[k]["r99"])


    pairs_nl = [(m, s) for m, s in pairs7 if (m, "noloop", s) in by_mrs]
    nl_summary = None
    if pairs_nl:
        m_nl = np.array([100 * by_mrs[(m, "noloop", s)]["miss"] for m, s in pairs_nl])
        m_cf_nl = np.array([100 * by_mrs[(m, "comity-full", s)]["miss"] for m, s in pairs_nl])
        d_nl = np.array([100 * by_mrs[(m, "noloop", s)]["dmiss15_mean"] for m, s in pairs_nl])
        d_cf_nl = np.array([100 * by_mrs[(m, "comity-full", s)]["dmiss15_mean"] for m, s in pairs_nl])
        fb_nl = [by_mrs[(m, "noloop", s)]["fallbacks"] for m, s in pairs_nl]
        fb_cf = [by_mrs[(m, "comity-full", s)]["fallbacks"] for m, s in pairs_nl]
        nl_summary = dict(
            n_runs=len(pairs_nl),
            noloop_miss_pct=round(float(m_nl.mean()), 3),
            comity_full_miss_pct=round(float(m_cf_nl.mean()), 3),
            noloop_runs_le_2pct=int(np.sum(m_nl <= 2.0)),
            comity_full_runs_le_2pct=int(np.sum(m_cf_nl <= 2.0)),
            noloop_dmiss15_pct=round(float(d_nl.mean()), 3),
            comity_full_dmiss15_pct=round(float(d_cf_nl.mean()), 3),
            noloop_fallbacks_mean=round(float(np.mean(fb_nl)), 2),
            comity_full_fallbacks_mean=round(float(np.mean(fb_cf)), 2),
            p_miss_lower=wtest(m_cf_nl - m_nl, "less"),
        )


    pairs_nv = [(m, s) for m in ("mobilenetv3_small", "yolo11n") for s in seeds
                if (m, "naive-stack", s) in by_mrs and (m, "comity-full", s) in by_mrs]
    coupling = {}
    for m in ("mobilenetv3_small", "yolo11n"):
        ps = [(mm, s) for mm, s in pairs_nv if mm == m]
        if not ps:
            continue
        coupling[m] = {
            rt: dict(
                dmiss15_pct=round(float(np.mean([100 * by_mrs[(m, rt, s)]["dmiss15_mean"] for _, s in ps])), 3),
                miss_pct=round(float(np.mean([100 * by_mrs[(m, rt, s)]["miss"] for _, s in ps])), 3),
                fallbacks_mean=round(float(np.mean([by_mrs[(m, rt, s)]["fallbacks"] for _, s in ps])), 2),
                m_up_mean=round(float(np.mean([by_mrs[(m, rt, s)]["gate"]["m_up"] for _, s in ps])), 2),
            )
            for rt in ("fixed-no-yield", "noloop", "naive-stack", "comity-full") if all((m, rt, s) in by_mrs for _, s in ps)
        }

    per_model = {}
    for m in ALL9:
        per_model[m] = {}
        for rt in ("fixed-no-yield", "noloop", "comity-full", "comity-Gp90", "naive-stack"):
            rs = [by_mrs[(m, rt, s)] for s in seeds if (m, rt, s) in by_mrs]
            if not rs:
                continue
            per_model[m][rt] = dict(
                n=len(rs),
                dmiss15_pct=round(float(np.mean([100 * x["dmiss15_mean"] for x in rs])), 3),
                r99=round(float(np.mean([x["r99_mean"] for x in rs])), 4),
                miss_pct=round(float(np.mean([100 * x["miss"] for x in rs])), 3),
                be_gpu_thr=round(float(np.mean([x["be_gpu_thr"] for x in rs if x.get("be_gpu_thr") is not None])), 4),
                fallbacks=round(float(np.mean([x["fallbacks"] for x in rs])), 2),
                gpu_mhz=round(float(np.mean([x["gpu_mhz_mean"] for x in rs])), 1),
                power_w=round(float(np.mean([x["power_w"] for x in rs])), 2),
            )

    return dict(
        n_runs_admitted7=len(pairs7),
        n_phases_admitted7=len(ph_no),
        n_runs_all9=len(pairs9),
        admitted7=dict(
            no_yield=dict(dmiss15_pct=round(float(d15_no.mean()), 3), r99=round(float(r99_no.mean()), 4),
                          miss_pct=round(float(m_no.mean()), 3), runs_le_2pct=int(np.sum(m_no <= 2.0))),
            comity_full=dict(dmiss15_pct=round(float(d15_cf.mean()), 3), r99=round(float(r99_cf.mean()), 4),
                             miss_pct=round(float(m_cf.mean()), 3), runs_le_2pct=int(np.sum(m_cf <= 2.0))),
            wins_dmiss15=f"{int(np.sum(d15_cf < d15_no))}/{len(pairs7)}",
            wins_r99=f"{int(np.sum(r99_cf < r99_no))}/{len(pairs7)}",
            p_r99_runs=wtest(r99_cf - r99_no, "less"),
            p_dmiss15_phases=wtest(np.array(ph_cf) - np.array(ph_no), "less"),
            p_r99_phases=wtest(np.array(ph_r99_cf) - np.array(ph_r99_no), "less"),
        ),
        primary_holm=dict(
            H1_dmiss15_admitted7=dict(p_raw=p_h1, p_holm=p_holm[0]),
            H2_own_miss_noninf_1pt=dict(diff_pct=round(float((m_cf - m_no).mean()), 3), p_raw=p_h2, p_holm=p_holm[1]),
            H3_policy_check_all9=dict(p_raw=p_h3, p_holm=p_holm[2]),
        ),
        policies_all9=dict(
            no_yield=dict(dmiss15_pct=round(float(pol_no_d15.mean()), 3), r99=round(float(pol_no_r99.mean()), 4),
                          miss_pct=round(float(pol_no_m.mean()), 3), runs_le_2pct=int(np.sum(pol_no_m <= 2.0))),
            check_plus_full=dict(dmiss15_pct=round(float(pol_chk_d15.mean()), 3), r99=round(float(pol_chk_r99.mean()), 4),
                                 miss_pct=round(float(pol_chk_m.mean()), 3), runs_le_2pct=int(np.sum(pol_chk_m <= 2.0))),
            all_full_G50=dict(dmiss15_pct=round(float(pol_all_d15.mean()), 3), r99=round(float(pol_all_r99.mean()), 4),
                              miss_pct=round(float(pol_all_m.mean()), 3), runs_le_2pct=int(np.sum(pol_all_m <= 2.0))),
            all_full_segGp90=dict(
                dmiss15_pct=round(float(pol_gp90_d15.mean()), 3) if len(pol_gp90_d15) == len(pairs9) else None,
                r99=round(float(pol_gp90_r99.mean()), 4) if len(pol_gp90_r99) == len(pairs9) else None,
                miss_pct=round(float(pol_gp90_m.mean()), 3) if len(pol_gp90_m) == len(pairs9) else None,
                runs_le_2pct=int(np.sum(pol_gp90_m <= 2.0)) if len(pol_gp90_m) == len(pairs9) else None,
                p_dmiss15_vs_no=wtest(pol_gp90_d15 - pol_no_d15, "less") if len(pol_gp90_d15) == len(pairs9) else None,
                p_r99_vs_no=wtest(pol_gp90_r99 - pol_no_r99, "less") if len(pol_gp90_r99) == len(pairs9) else None,
            ),
        ),
        noloop_comparison=nl_summary,
        coupling_ablation=coupling,
        per_model=per_model,
    )


def analyze_cells(fname, arms, calib):
    path = os.path.join(R, fname)
    if not os.path.exists(path):
        return None
    by_cell = collections.defaultdict(lambda: collections.defaultdict(list))
    for line in open(path):
        r = json.loads(line)
        if r["arm"] in arms:
            ap99 = calib["neigh"][r["cotenant"]]["alone"]["p99"]
            r["r99"] = r["ct_p99"] / ap99
            by_cell[(r["model"], r["cotenant"], r["load"])][r["arm"]].append(r)
    cells = sorted(k for k, v in by_cell.items() if all(a in v for a in arms))
    arm_means = {}
    for a in arms:
        d15 = [100 * np.mean([x["ct_dmiss1.5"] for x in by_cell[c][a]]) for c in cells]
        r99 = [np.mean([x["r99"] for x in by_cell[c][a]]) for c in cells]
        miss = [100 * np.mean([x["miss"] for x in by_cell[c][a]]) for c in cells]
        forced = [np.mean([x.get("forced", 0) / max(x.get("submitted", 1), 1) * 100 for x in by_cell[c][a]]) for c in cells]
        arm_means[a] = dict(
            n_cells=len(cells),
            dmiss15_pct=round(float(np.mean(d15)), 3),
            r99=round(float(np.mean(r99)), 4),
            miss_pct=round(float(np.mean(miss)), 3),
            forced_pct=round(float(np.mean(forced)), 2),
            cells_le_2pct=int(sum(m <= 2.0 for m in miss)),
        )
    per_model = {}
    for m in sorted({c[0] for c in cells}):
        mc = [c for c in cells if c[0] == m]
        per_model[m] = {
            a: dict(
                dmiss15_pct=round(float(np.mean([100 * np.mean([x["ct_dmiss1.5"] for x in by_cell[c][a]]) for c in mc])), 3),
                r99=round(float(np.mean([np.mean([x["r99"] for x in by_cell[c][a]]) for c in mc])), 4),
                miss_pct=round(float(np.mean([100 * np.mean([x["miss"] for x in by_cell[c][a]]) for c in mc])), 3),
                forced_pct=round(float(np.mean([np.mean([x.get("forced", 0) / max(x.get("submitted", 1), 1) * 100 for x in by_cell[c][a]]) for c in mc])), 2),
                G_ms=round(float(np.mean([np.mean([x.get("G_ms", 0) for x in by_cell[c][a]]) for c in mc])), 2),
            )
            for a in arms
        }
    vec = lambda a, q: np.array([np.mean([x[q] for x in by_cell[c][a]]) for c in cells])
    tests = {}
    if set(arms) == {"typed", "yield2-old", "yield2-fix", "yield10"}:
        tests["fix_vs_old_miss_two_sided"] = wtest(vec("yield2-fix", "miss") - vec("yield2-old", "miss"), "two-sided")
        tests["fix_vs_old_dmiss15_less"] = wtest(vec("yield2-fix", "ct_dmiss1.5") - vec("yield2-old", "ct_dmiss1.5"), "less")
        tests["yield10_vs_typed_dmiss15_less"] = wtest(vec("yield10", "ct_dmiss1.5") - vec("typed", "ct_dmiss1.5"), "less")
    elif set(arms) == {"typed", "yield10-G50", "yield10-Gp90"}:
        tests["Gp90_vs_typed_dmiss15_less"] = wtest(vec("yield10-Gp90", "ct_dmiss1.5") - vec("typed", "ct_dmiss1.5"), "less")
        tests["Gp90_vs_G50_r99_less"] = wtest(vec("yield10-Gp90", "r99") - vec("yield10-G50", "r99"), "less")
        tests["Gp90_vs_typed_r99_two_sided"] = wtest(vec("yield10-Gp90", "r99") - vec("typed", "r99"), "two-sided")
    elif set(arms) == {"typed", "static-grid", "pll-grid"}:
        tests["pll_vs_static_dmiss15_less"] = wtest(vec("pll-grid", "ct_dmiss1.5") - vec("static-grid", "ct_dmiss1.5"), "less")
        tests["pll_vs_typed_dmiss15_less"] = wtest(vec("pll-grid", "ct_dmiss1.5") - vec("typed", "ct_dmiss1.5"), "less")
        tests["pll_vs_static_r99_less"] = wtest(vec("pll-grid", "r99") - vec("static-grid", "r99"), "less")
    return dict(n_cells=len(cells), arms=arm_means, per_model=per_model, tests=tests)


if __name__ == "__main__":
    calib = json.load(open(os.path.join(R, "r27_calib.json")))
    out = dict(
        calib=dict(clocks=calib["clocks"], fixed_design=calib["fixed_design"],
                   neigh={k: dict(spec=v["spec"], alone_p99=v["alone"]["p99"], podgov_alone_p99=v["alone"].get("podgov_p99"),
                                  d15_ms=v["d15_ms"], d20_ms=v["d20_ms"],
                                  podgov_gpu_mhz=v["alone"].get("podgov_gpu_mhz")) for k, v in calib["neigh"].items()}),
        timeline=analyze_timeline(calib),
        alg_cells=analyze_cells("r27_alg_cells.jsonl", ("typed", "yield2-old", "yield2-fix", "yield10"), calib),
        seg_cells=analyze_cells("r27_seg_cells.jsonl", ("typed", "yield10-G50", "yield10-Gp90"), calib),
        drift_cells=analyze_cells("r27_drift_cells.jsonl", ("typed", "static-grid", "pll-grid"), calib),
    )
    with open(os.path.join(R, "r27_summary.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
