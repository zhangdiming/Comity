import collections, glob, gzip, json, os
import numpy as np
from scipy.stats import t as student_t, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
ADMITTED7 = ("mobilenetv3_small", "efficientnet_lite0", "deit_tiny", "yolov8n", "yolo11n", "yolov8s", "yolo11s")


def wtest(diff, alt="less", zero_method="wilcox"):
    diff = np.asarray(diff, dtype=float)
    nz = diff[diff != 0]
    if len(nz) == 0:
        return 1.0
    return float(wilcoxon(diff, alternative=alt, zero_method=zero_method, method="auto").pvalue)


def holm(pvals):
    idx = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, i in enumerate(idx):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def ucb95(vals):
    arr = np.asarray(vals, dtype=float)
    n = len(arr)
    mu = float(arr.mean())
    if n < 2:
        return dict(mean=round(mu, 4), se=None, ucb95=None, n=n)
    se = float(arr.std(ddof=1) / np.sqrt(n))
    tcrit = float(student_t.ppf(0.95, df=n - 1))
    return dict(mean=round(mu, 4), se=round(se, 4), ucb95=round(mu + tcrit * se, 4), n=n)


def analyze_coloc():
    path = os.path.join(R, "r29_coloc_stats.jsonl")
    if not os.path.exists(path):
        return None
    by_mrs = {}
    for line in open(path):
        r = json.loads(line)
        by_mrs[(r["model"], r["rt"], r["seed"])] = r
    seeds = sorted({s for (_, _, s) in by_mrs})
    rts = ("fixed-no-yield", "comity-nowait", "comity-full")
    pairs = [(m, s) for m in ADMITTED7 for s in seeds if all((m, rt, s) in by_mrs for rt in rts)]

    def vec(rt, key, scale=1.0):
        return np.array([scale * by_mrs[(m, rt, s)][key] for m, s in pairs], dtype=float)

    dp_fix = vec("fixed-no-yield", "dmiss_period_mean", 100.0)
    dp_nw = vec("comity-nowait", "dmiss_period_mean", 100.0)
    dp_cf = vec("comity-full", "dmiss_period_mean", 100.0)

    r99_fix = vec("fixed-no-yield", "r99_podgov_mean", 1.0)
    r99_nw = vec("comity-nowait", "r99_podgov_mean", 1.0)
    r99_cf = vec("comity-full", "r99_podgov_mean", 1.0)

    m_fix = vec("fixed-no-yield", "miss", 100.0)
    m_nw = vec("comity-nowait", "miss", 100.0)
    m_cf = vec("comity-full", "miss", 100.0)

    mhz_fix = vec("fixed-no-yield", "gpu_mhz_mean", 1.0)
    mhz_nw = vec("comity-nowait", "gpu_mhz_mean", 1.0)
    mhz_cf = vec("comity-full", "gpu_mhz_mean", 1.0)


    mod_dp_vs_fix, mod_dp_vs_nw = [], []
    mod_m_vs_fix, mod_m_vs_nw = [], []
    for m in ADMITTED7:
        ms = [s for (mm, s) in pairs if mm == m]
        if ms:
            mod_dp_vs_fix.append(float(np.mean([100 * (by_mrs[(m, "comity-full", s)]["dmiss_period_mean"] - by_mrs[(m, "fixed-no-yield", s)]["dmiss_period_mean"]) for s in ms])))
            mod_dp_vs_nw.append(float(np.mean([100 * (by_mrs[(m, "comity-full", s)]["dmiss_period_mean"] - by_mrs[(m, "comity-nowait", s)]["dmiss_period_mean"]) for s in ms])))
            mod_m_vs_fix.append(float(np.mean([100 * (by_mrs[(m, "comity-full", s)]["miss"] - by_mrs[(m, "fixed-no-yield", s)]["miss"]) for s in ms])))
            mod_m_vs_nw.append(float(np.mean([100 * (by_mrs[(m, "comity-full", s)]["miss"] - by_mrs[(m, "comity-nowait", s)]["miss"]) for s in ms])))

    p_h1a = wtest(dp_cf - dp_fix, "less")
    p_h1b = wtest(dp_cf - dp_nw, "less")
    p_h2a = wtest((m_cf - m_nw) - 1.0, "less")
    p_h2b = wtest((m_cf - m_fix) - 1.0, "less")
    p_holm = holm([p_h1a, p_h1b, p_h2a, p_h2b])

    pm_h1a = wtest(mod_dp_vs_fix, "less")
    pm_h1b = wtest(mod_dp_vs_nw, "less")
    pm_h2a = wtest(np.asarray(mod_m_vs_nw) - 1.0, "less")
    pm_h2b = wtest(np.asarray(mod_m_vs_fix) - 1.0, "less")
    pm_holm = holm([pm_h1a, pm_h1b, pm_h2a, pm_h2b])

    def arm_sum(rt, dp, r99, m, mhz):
        rs = [by_mrs[(mm, rt, s)] for mm, s in pairs]
        return dict(
            n=len(rs),
            dmiss_period_pct=round(float(dp.mean()), 3),
            r99_podgov=round(float(r99.mean()), 4),
            miss_pct=round(float(m.mean()), 3),
            runs_le_2pct=int(np.sum(m <= 2.0)),
            gpu_mhz=round(float(mhz.mean()), 1),
            be_gpu_thr=round(float(np.mean([x["be_gpu_thr"] for x in rs if x.get("be_gpu_thr") is not None])), 4),
            fallbacks=round(float(np.mean([x["fallbacks"] for x in rs])), 2),
            tracker_cpu_ms=round(float(np.mean([x["tracker_cpu_ms"] for x in rs if x.get("tracker_cpu_ms") is not None])), 1),
            power_w=round(float(np.mean([x["power_w"] for x in rs])), 2),
            temp_max_c=round(float(max(x["temp_max_c"] for x in rs)), 1),
        )

    per_model = {}
    for m in ADMITTED7:
        per_model[m] = {}
        for rt in rts:
            rs = [by_mrs[(m, rt, s)] for s in seeds if (m, rt, s) in by_mrs]
            if not rs:
                continue
            per_model[m][rt] = dict(
                n=len(rs), lam_op=rs[0]["lam_op"],
                dmiss_period_pct=round(float(np.mean([100 * x["dmiss_period_mean"] for x in rs])), 3),
                r99_podgov=round(float(np.mean([x["r99_podgov_mean"] for x in rs])), 4),
                miss_pct=round(float(np.mean([100 * x["miss"] for x in rs])), 3),
                runs_le_2pct=int(sum(100 * x["miss"] <= 2.0 for x in rs)),
                gpu_mhz=round(float(np.mean([x["gpu_mhz_mean"] for x in rs])), 1),
                fallbacks=round(float(np.mean([x["fallbacks"] for x in rs])), 2),
                tracker_cpu_ms=round(float(np.mean([x["tracker_cpu_ms"] for x in rs if x.get("tracker_cpu_ms") is not None])), 1),
            )


    by_nb = collections.defaultdict(lambda: collections.defaultdict(list))
    for m, s in pairs:
        for rt in rts:
            for k, v in by_mrs[(m, rt, s)]["per_phase"].items():
                by_nb[(v["nb"], rt)]["dP"].append(100.0 * v["dmiss_period"])
                by_nb[(v["nb"], rt)]["r99"].append(v["r99_podgov"])
    per_neigh = {}
    for nb in ("lat_t1", "lat_t2", "lat_t3", "lat_t4"):
        per_neigh[nb] = {
            rt: dict(
                dmiss_period_pct=round(float(np.mean(by_nb[(nb, rt)]["dP"])), 2),
                r99_podgov=round(float(np.mean(by_nb[(nb, rt)]["r99"])), 3),
            )
            for rt in rts if by_nb[(nb, rt)]["dP"]
        }

    return dict(
        seeds=seeds,
        n_runs=len(pairs),
        arms={
            "fixed-no-yield": arm_sum("fixed-no-yield", dp_fix, r99_fix, m_fix, mhz_fix),
            "comity-nowait": arm_sum("comity-nowait", dp_nw, r99_nw, m_nw, mhz_nw),
            "comity-full": arm_sum("comity-full", dp_cf, r99_cf, m_cf, mhz_cf),
        },
        wins=dict(
            dP_cf_vs_fix=f"{int(np.sum(dp_cf < dp_fix))}/{len(pairs)}",
            dP_cf_vs_nw=f"{int(np.sum(dp_cf < dp_nw))}/{len(pairs)}",
            r99_cf_vs_fix=f"{int(np.sum(r99_cf < r99_fix))}/{len(pairs)}",
            r99_cf_vs_nw=f"{int(np.sum(r99_cf < r99_nw))}/{len(pairs)}",
            joint_dP_vs_fix_and_le2pct=f"{int(np.sum((dp_cf < dp_fix) & (m_cf <= 2.0)))}/{len(pairs)}",
            joint_dP_vs_nw_and_le2pct=f"{int(np.sum((dp_cf < dp_nw) & (m_cf <= 2.0)))}/{len(pairs)}",
            models_dP_vs_fix=f"{sum(d < 0 for d in mod_dp_vs_fix)}/{len(mod_dp_vs_fix)}",
            models_dP_vs_nw=f"{sum(d < 0 for d in mod_dp_vs_nw)}/{len(mod_dp_vs_nw)}",
        ),
        primary_holm_runs=dict(
            H1a_dP_vs_fix=dict(diff_pp=round(float((dp_cf - dp_fix).mean()), 3), p_raw=p_h1a, p_holm=p_holm[0]),
            H1b_dP_vs_nowait=dict(diff_pp=round(float((dp_cf - dp_nw).mean()), 3), p_raw=p_h1b, p_holm=p_holm[1]),
            H2a_miss_vs_nowait_1pt=dict(diff_pp=round(float((m_cf - m_nw).mean()), 3), p_raw=p_h2a, p_holm=p_holm[2], ucb_runs=ucb95(m_cf - m_nw)),
            H2b_miss_vs_fix_1pt=dict(diff_pp=round(float((m_cf - m_fix).mean()), 3), p_raw=p_h2b, p_holm=p_holm[3], ucb_runs=ucb95(m_cf - m_fix)),
        ),
        coprimary_holm_models=dict(
            H1a_dP_vs_fix=dict(diff_pp=round(float(np.mean(mod_dp_vs_fix)), 3), p_raw=pm_h1a, p_holm=pm_holm[0]),
            H1b_dP_vs_nowait=dict(diff_pp=round(float(np.mean(mod_dp_vs_nw)), 3), p_raw=pm_h1b, p_holm=pm_holm[1]),
            H2a_miss_vs_nowait_1pt=dict(diff_pp=round(float(np.mean(mod_m_vs_nw)), 3), p_raw=pm_h2a, p_holm=pm_holm[2], ucb_models=ucb95(mod_m_vs_nw)),
            H2b_miss_vs_fix_1pt=dict(diff_pp=round(float(np.mean(mod_m_vs_fix)), 3), p_raw=pm_h2b, p_holm=pm_holm[3], ucb_models=ucb95(mod_m_vs_fix)),
        ),
        secondary=dict(
            p_r99_vs_fix=wtest(r99_cf - r99_fix, "less"),
            p_r99_vs_nowait=wtest(r99_cf - r99_nw, "less"),
        ),
        per_neigh=per_neigh,
        per_model=per_model,
    )


def analyze_dram_matched():
    path = os.path.join(R, "r29_dram_matched.jsonl")
    if not os.path.exists(path):
        return None
    by_m = collections.defaultdict(lambda: collections.defaultdict(list))
    for line in open(path):
        r = json.loads(line)
        if r.get("mem_gbps") is not None:
            by_m[r["model"]][r["placement"]].append(r)
    rows = []
    diffs = []
    for m in sorted(by_m):
        if "gpur" not in by_m[m] or "gpud" not in by_m[m]:
            continue
        gr = float(np.mean([x["mem_gbps"] for x in by_m[m]["gpur"]]))
        gd = float(np.mean([x["mem_gbps"] for x in by_m[m]["gpud"]]))
        thr_r = float(np.mean([x["thr"] for x in by_m[m]["gpur"] if x.get("thr")]))
        thr_d = float(np.mean([x["thr"] for x in by_m[m]["gpud"] if x.get("thr")]))
        ms_r = 100.0 * float(np.mean([x["miss"] for x in by_m[m]["gpur"]]))
        ms_d = 100.0 * float(np.mean([x["miss"] for x in by_m[m]["gpud"]]))
        soc_r = float(np.mean([x["p_soc_w"] for x in by_m[m]["gpur"] if x.get("p_soc_w") is not None]))
        soc_d = float(np.mean([x["p_soc_w"] for x in by_m[m]["gpud"] if x.get("p_soc_w") is not None]))

        gap_pct = (gr - gd) / max(gd, 1e-9) * 100.0
        diffs.append(gr - gd)
        rows.append(dict(
            model=m, gpur_gbps=round(gr, 3), gpud_gbps=round(gd, 3),
            gpur_over_gpud_pct=round(gap_pct, 2),
            gpur_thr=round(thr_r, 1), gpud_thr=round(thr_d, 1),
            gpur_miss=round(ms_r, 2), gpud_miss=round(ms_d, 2),
            gpur_soc_w=round(soc_r, 2), gpud_soc_w=round(soc_d, 2),
        ))
    return dict(
        n_models=len(rows),
        gpur_higher_bw=f"{sum(d > 0 for d in diffs)}/{len(diffs)}",
        mean_gpur_over_gpud_pct=round(float(np.mean([x["gpur_over_gpud_pct"] for x in rows])), 2) if rows else None,
        wilcoxon_two_sided_p=wtest(diffs, "two-sided") if rows else 1.0,
        per_model=rows,
    )


def audit_outputs():
    ref = {}
    yld_recs = []
    total_done = 0
    full_d = os.path.join(HERE, "traces_r29_coloc")
    if os.path.isdir(full_d):
        for fp in sorted(glob.glob(os.path.join(full_d, "*.json.gz"))):
            tr = json.load(gzip.open(fp, "rt"))
            m = tr["args"]["model"]
            for r in tr["records"]:
                if r.get("dropped") or r.get("result") is None:
                    continue
                total_done += 1
                cfg = r["cfg"]; pl = cfg.split("-")[0]; img = r["img"]; res = r["result"]
                if cfg.endswith("-y"):
                    st = r.get("stages") or {}
                    wait_ms = ((st.get("gate", 0.0) - st.get("gate0", 0.0)) * 1e3) if ("gate" in st and "gate0" in st) else 0.0
                    yld_recs.append((m, pl, img, res, wait_ms > 0.1))
                else:
                    ref.setdefault((m, pl, img), res)
    cross_ok = cross_bad = internal_ok = internal_bad = delayed = 0
    internal_ref = {}
    for m, pl, img, res, is_del in yld_recs:
        if is_del:
            delayed += 1
        key = (m, pl, img)
        if key in ref:
            if res == ref[key]:
                cross_ok += 1
            else:
                cross_bad += 1
        else:
            prev = internal_ref.setdefault(key, res)
            if res == prev:
                internal_ok += 1
            else:
                internal_bad += 1
    return dict(
        total_completed=total_done,
        yielding_total=len(yld_recs),
        cross_compared_ok=cross_ok,
        cross_compared_mismatches=cross_bad,
        internal_only_ok=internal_ok,
        internal_only_mismatches=internal_bad,
        delayed_gt_01ms=delayed,
    )


if __name__ == "__main__":
    calib = json.load(open(os.path.join(R, "r29_calib.json")))
    out = dict(
        calib=dict(
            clocks=calib["clocks"],
            fixed_design=calib["fixed_design"],
            neigh={k: v["alone"] | dict(spec=v["spec"], period_ms=v["period_ms"]) for k, v in calib["neigh"].items()},
            lam_op={k: dict(sat_1020=v["sat_1020"], lam_op=v["lam_op"], frac=v["frac"]) for k, v in calib["lam_op"].items()},
            be=calib["be"],
        ),
        coloc_feasible_timeline=analyze_coloc(),
        dram_matched_control=analyze_dram_matched(),
        output_audit=audit_outputs(),
    )
    with open(os.path.join(R, "r29_summary.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
