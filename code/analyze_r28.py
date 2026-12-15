import collections, glob, gzip, json, os
import numpy as np
from scipy.stats import binomtest, spearmanr, t as student_t, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")

ADMITTED7 = ("mobilenetv3_small", "efficientnet_lite0", "deit_tiny", "yolov8n", "yolo11n", "yolov8s", "yolo11s")
SEG2 = ("yolo11n_seg", "yolov8n_seg")
ALL9 = ADMITTED7 + SEG2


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


def upper_bound_95(vals):
    arr = np.asarray(vals, dtype=float)
    n = len(arr)
    mu = float(arr.mean())
    if n < 2:
        return dict(mean=round(mu, 4), ucb95=None, n=n)
    se = float(arr.std(ddof=1) / np.sqrt(n))
    tcrit = float(student_t.ppf(0.95, df=n - 1))
    return dict(mean=round(mu, 4), se=round(se, 4), ucb95=round(mu + tcrit * se, 4), n=n)


def analyze_overload():
    path = os.path.join(R, "r28_overload_stats.jsonl")
    if not os.path.exists(path):
        return None
    by_rs = {}
    for line in open(path):
        r = json.loads(line)
        by_rs[(r["rt"], r["seed"])] = r
    seeds = sorted({s for (_, s) in by_rs if all((rt, s) in by_rs for rt in ("fixed-no-yield", "comity-pypoll", "comity-full"))})
    if not seeds:
        return None
    arms = {}
    for rt in ("fixed-no-yield", "comity-pypoll", "comity-full"):
        rs = [by_rs[(rt, s)] for s in seeds]
        arms[rt] = dict(
            n=len(rs),
            miss_pct=round(float(np.mean([100 * x["miss"] for x in rs])), 3),
            phase5_miss_pct=round(float(np.mean([100 * x["own_by_phase"].get("5", 0.0) for x in rs])), 3),
            dmiss15_pct=round(float(np.mean([100 * x["dmiss15_mean"] for x in rs])), 3),
            dmiss_period_pct=round(float(np.mean([100 * x["dmiss_period_mean"] for x in rs])), 3),
            r99=round(float(np.mean([x["r99_mean"] for x in rs])), 4),
            fallbacks=round(float(np.mean([x["fallbacks"] for x in rs])), 2),
            tracker_cpu_ms=round(float(np.mean([x["tracker_cpu_ms"] for x in rs if x.get("tracker_cpu_ms") is not None])), 2),
            submitter_cpu_ms=round(float(np.mean([x["submitter_cpu_ms"] for x in rs if x.get("submitter_cpu_ms") is not None])), 2),
            per_seed=[dict(seed=s, miss_pct=round(100 * by_rs[(rt, s)]["miss"], 3),
                           p5_pct=round(100 * by_rs[(rt, s)]["own_by_phase"].get("5", 0.0), 3),
                           dmiss15_pct=round(100 * by_rs[(rt, s)]["dmiss15_mean"], 3)) for s in seeds],
        )
    m_py = np.array([100 * by_rs[("comity-pypoll", s)]["miss"] for s in seeds])
    m_cf = np.array([100 * by_rs[("comity-full", s)]["miss"] for s in seeds])
    m_no = np.array([100 * by_rs[("fixed-no-yield", s)]["miss"] for s in seeds])
    return dict(
        seeds=seeds,
        arms=arms,
        P1_cf_vs_pypoll_miss_less=wtest(m_cf - m_py, "less"),
        cf_vs_pypoll_wins=f"{int(np.sum(m_cf < m_py))}/{len(seeds)}",
        cf_vs_pypoll_diff_pp=round(float((m_cf - m_py).mean()), 3),
        cf_vs_noyield_diff_pp=round(float((m_cf - m_no).mean()), 3),
        pypoll_vs_noyield_diff_pp=round(float((m_py - m_no).mean()), 3),
    )


def analyze_dvfs_sat(calib):
    path = os.path.join(R, "r28_dvfs_sat_stats.jsonl")
    if not os.path.exists(path):
        return None
    by_mrs = {}
    for line in open(path):
        r = json.loads(line)
        by_mrs[(r["model"], r["rt"], r["seed"])] = r
    seeds = sorted({s for (_, _, s) in by_mrs})

    pairs7 = [(m, s) for m in ADMITTED7 for s in seeds
              if (m, "fixed-no-yield", s) in by_mrs and (m, "comity-full", s) in by_mrs]
    pairs9 = [(m, s) for m in ALL9 for s in seeds
              if (m, "fixed-no-yield", s) in by_mrs and (m, "comity-full", s) in by_mrs]

    def arr(pairs, key, scale=1.0, rt_fn=None):
        vals = []
        for m, s in pairs:
            rt = rt_fn(m) if rt_fn else "fixed-no-yield"
            vals.append(scale * by_mrs[(m, rt, s)][key])
        return np.array(vals, dtype=float)

    d15_no = arr(pairs7, "dmiss15_mean", 100.0, lambda _: "fixed-no-yield")
    d15_cf = arr(pairs7, "dmiss15_mean", 100.0, lambda _: "comity-full")
    d20_no = arr(pairs7, "dmiss20_mean", 100.0, lambda _: "fixed-no-yield")
    d20_cf = arr(pairs7, "dmiss20_mean", 100.0, lambda _: "comity-full")
    dp_no = arr(pairs7, "dmiss_period_mean", 100.0, lambda _: "fixed-no-yield")
    dp_cf = arr(pairs7, "dmiss_period_mean", 100.0, lambda _: "comity-full")
    r99_no = arr(pairs7, "r99_mean", 1.0, lambda _: "fixed-no-yield")
    r99_cf = arr(pairs7, "r99_mean", 1.0, lambda _: "comity-full")
    m_no = arr(pairs7, "miss", 100.0, lambda _: "fixed-no-yield")
    m_cf = arr(pairs7, "miss", 100.0, lambda _: "comity-full")


    mod_diffs = []
    mod_d15_diffs = []
    for m in ADMITTED7:
        ms = [s for (mm, s) in pairs7 if mm == m]
        if ms:
            mod_diffs.append(float(np.mean([100 * (by_mrs[(m, "comity-full", s)]["miss"] - by_mrs[(m, "fixed-no-yield", s)]["miss"]) for s in ms])))
            mod_d15_diffs.append(float(np.mean([100 * (by_mrs[(m, "comity-full", s)]["dmiss15_mean"] - by_mrs[(m, "fixed-no-yield", s)]["dmiss15_mean"]) for s in ms])))


    chk_rt = lambda m: "comity-full" if m in ADMITTED7 else "fixed-no-yield"
    pol_no_d15 = arr(pairs9, "dmiss15_mean", 100.0, lambda _: "fixed-no-yield")
    pol_chk_d15 = arr(pairs9, "dmiss15_mean", 100.0, chk_rt)
    pol_all_d15 = arr(pairs9, "dmiss15_mean", 100.0, lambda _: "comity-full")

    pol_no_d20 = arr(pairs9, "dmiss20_mean", 100.0, lambda _: "fixed-no-yield")
    pol_chk_d20 = arr(pairs9, "dmiss20_mean", 100.0, chk_rt)
    pol_all_d20 = arr(pairs9, "dmiss20_mean", 100.0, lambda _: "comity-full")

    pol_no_dp = arr(pairs9, "dmiss_period_mean", 100.0, lambda _: "fixed-no-yield")
    pol_chk_dp = arr(pairs9, "dmiss_period_mean", 100.0, chk_rt)
    pol_all_dp = arr(pairs9, "dmiss_period_mean", 100.0, lambda _: "comity-full")

    pol_no_r99 = arr(pairs9, "r99_mean", 1.0, lambda _: "fixed-no-yield")
    pol_chk_r99 = arr(pairs9, "r99_mean", 1.0, chk_rt)
    pol_all_r99 = arr(pairs9, "r99_mean", 1.0, lambda _: "comity-full")

    pol_no_m = arr(pairs9, "miss", 100.0, lambda _: "fixed-no-yield")
    pol_chk_m = arr(pairs9, "miss", 100.0, chk_rt)
    pol_all_m = arr(pairs9, "miss", 100.0, lambda _: "comity-full")

    p_h1 = wtest(d15_cf - d15_no, "less")
    p_h2 = wtest((m_cf - m_no) - 1.0, "less")
    p_h3 = wtest(pol_chk_d15 - pol_no_d15, "less")
    p_h3_pratt = wtest(pol_chk_d15 - pol_no_d15, "less", zero_method="pratt")
    p_holm = holm([p_h1, p_h2, p_h3])

    joint_ok_7 = int(np.sum((d15_cf < d15_no) & (m_cf <= 2.0)))
    joint_ok_all9 = int(np.sum((pol_all_d15 < pol_no_d15) & (pol_all_m <= 2.0)))


    per_model = {}
    for m in ALL9:
        per_model[m] = {}
        for rt in ("fixed-no-yield", "comity-full"):
            rs = [by_mrs[(m, rt, s)] for s in seeds if (m, rt, s) in by_mrs]
            if not rs:
                continue
            per_model[m][rt] = dict(
                n=len(rs),
                sat_used=rs[0]["sat_used"],
                sat_1020=rs[0]["sat_1020"],
                dmiss15_pct=round(float(np.mean([100 * x["dmiss15_mean"] for x in rs])), 3),
                dmiss20_pct=round(float(np.mean([100 * x["dmiss20_mean"] for x in rs])), 3),
                dmiss_period_pct=round(float(np.mean([100 * x["dmiss_period_mean"] for x in rs])), 3),
                r99=round(float(np.mean([x["r99_mean"] for x in rs])), 4),
                miss_pct=round(float(np.mean([100 * x["miss"] for x in rs])), 3),
                runs_le_2pct=int(sum(100 * x["miss"] <= 2.0 for x in rs)),
                be_gpu_thr=round(float(np.mean([x["be_gpu_thr"] for x in rs if x.get("be_gpu_thr") is not None])), 4),
                be_cpu_thr=round(float(np.mean([x["be_cpu_thr"] for x in rs if x.get("be_cpu_thr") is not None])), 4),
                fallbacks=round(float(np.mean([x["fallbacks"] for x in rs])), 2),
                gpu_mhz=round(float(np.mean([x["gpu_mhz_mean"] for x in rs])), 1),
                power_w=round(float(np.mean([x["power_w"] for x in rs])), 2),
                temp_max_c=round(float(max(x["temp_max_c"] for x in rs)), 1),
                tracker_cpu_ms=round(float(np.mean([x["tracker_cpu_ms"] for x in rs if x.get("tracker_cpu_ms") is not None])), 2),
                submitter_cpu_ms=round(float(np.mean([x["submitter_cpu_ms"] for x in rs if x.get("submitter_cpu_ms") is not None])), 2),
            )

    def pol_dict(d15, d20, dp, r99, m):
        return dict(
            dmiss15_pct=round(float(d15.mean()), 3),
            dmiss20_pct=round(float(d20.mean()), 3),
            dmiss_period_pct=round(float(dp.mean()), 3),
            r99=round(float(r99.mean()), 4),
            miss_pct=round(float(m.mean()), 3),
            runs_le_2pct=int(np.sum(m <= 2.0)),
        )

    return dict(
        seeds=seeds,
        n_runs_admitted7=len(pairs7),
        n_runs_all9=len(pairs9),
        admitted7=dict(
            no_yield=pol_dict(d15_no, d20_no, dp_no, r99_no, m_no),
            comity_full=pol_dict(d15_cf, d20_cf, dp_cf, r99_cf, m_cf),
            wins_dmiss15=f"{int(np.sum(d15_cf < d15_no))}/{len(pairs7)}",
            wins_dmiss20=f"{int(np.sum(d20_cf < d20_no))}/{len(pairs7)}",
            wins_dmiss_period=f"{int(np.sum(dp_cf < dp_no))}/{len(pairs7)}",
            wins_r99=f"{int(np.sum(r99_cf < r99_no))}/{len(pairs7)}",
            joint_dmiss15_and_le2pct=f"{joint_ok_7}/{len(pairs7)}",
            p_dmiss20=wtest(d20_cf - d20_no, "less"),
            p_dmiss_period=wtest(dp_cf - dp_no, "less"),
            p_r99=wtest(r99_cf - r99_no, "less"),
            own_miss_diff_runs=upper_bound_95(m_cf - m_no),
            own_miss_diff_models=upper_bound_95(mod_diffs),
            dmiss15_diff_models=upper_bound_95(mod_d15_diffs),
            p_dmiss15_models=wtest(mod_d15_diffs, "less"),
        ),
        primary_holm=dict(
            H1_dmiss15_admitted7=dict(p_raw=p_h1, p_holm=p_holm[0]),
            H2_own_miss_noninf_1pt=dict(diff_pct=round(float((m_cf - m_no).mean()), 3), p_raw=p_h2, p_holm=p_holm[1]),
            H3_policy_check_all9=dict(p_raw=p_h3, p_holm=p_holm[2], p_pratt=p_h3_pratt),
        ),
        policies_all9=dict(
            fixed_no_yield=pol_dict(pol_no_d15, pol_no_d20, pol_no_dp, pol_no_r99, pol_no_m),
            check_gated=pol_dict(pol_chk_d15, pol_chk_d20, pol_chk_dp, pol_chk_r99, pol_chk_m),
            yield_all=pol_dict(pol_all_d15, pol_all_d20, pol_all_dp, pol_all_r99, pol_all_m),
            yield_all_vs_no_dmiss15_p=wtest(pol_all_d15 - pol_no_d15, "less"),
            yield_all_vs_no_miss_diff_pp=round(float((pol_all_m - pol_no_m).mean()), 3),
            joint_yield_all_le2pct=f"{joint_ok_all9}/{len(pairs9)}",
        ),
        per_model=per_model,
    )


def analyze_be_gen():
    path = os.path.join(R, "r28_be_gen_cells.jsonl")
    if not os.path.exists(path):
        return None
    by_eng_cell = collections.defaultdict(lambda: collections.defaultdict(list))
    for line in open(path):
        r = json.loads(line)
        if r.get("ct_gpu_rel") is not None:
            by_eng_cell[(r["be_engine"], r["model"], r["load"])][r["placement"]].append(r)
    engines = sorted({k[0] for k in by_eng_cell})
    out = {}
    all_diffs = []
    for eng in engines:
        cells = sorted(k for k in by_eng_cell if k[0] == eng and "gpur" in by_eng_cell[k] and "gpud" in by_eng_cell[k])
        rows = []
        diffs = []
        wins = 0
        for _, m, L in cells:
            gr = float(np.mean([x["ct_gpu_rel"] for x in by_eng_cell[(eng, m, L)]["gpur"]]))
            gd = float(np.mean([x["ct_gpu_rel"] for x in by_eng_cell[(eng, m, L)]["gpud"]]))
            mr = float(np.mean([x["miss"] for x in by_eng_cell[(eng, m, L)]["gpur"]]))
            md = float(np.mean([x["miss"] for x in by_eng_cell[(eng, m, L)]["gpud"]]))
            gap_pct = (gr - gd) / max(gd, 1e-9) * 100.0
            if gr > gd:
                wins += 1
            diffs.append(gr - gd); all_diffs.append(gr - gd)
            rows.append(dict(model=m, load=L, gpur_rel=round(gr, 4), gpud_rel=round(gd, 4),
                             gap_pct=round(gap_pct, 2), gpur_miss=round(mr * 100, 2), gpud_miss=round(md * 100, 2)))
        out[eng] = dict(
            n_cells=len(cells),
            gpur_wins=f"{wins}/{len(cells)}",
            mean_gap_pct=round(float(np.mean([x["gap_pct"] for x in rows])), 2),
            sign_p=float(binomtest(wins, len(cells), 0.5, alternative="greater").pvalue) if cells else 1.0,
            wilcoxon_p=wtest([-d for d in diffs], "less") if cells else 1.0,
            cells=rows,
        )
    out["pooled"] = dict(
        n_cells=len(all_diffs),
        gpur_wins=f"{sum(d > 0 for d in all_diffs)}/{len(all_diffs)}",
        sign_p=float(binomtest(sum(d > 0 for d in all_diffs), len(all_diffs), 0.5, alternative="greater").pvalue) if all_diffs else 1.0,
        wilcoxon_p=wtest([-d for d in all_diffs], "less") if all_diffs else 1.0,
    )
    return out


def analyze_pred_rule():
    path = os.path.join(R, "r28_pred_rule_cells.jsonl")
    if not os.path.exists(path):
        return None
    by_cell = collections.defaultdict(lambda: collections.defaultdict(list))
    for line in open(path):
        r = json.loads(line)
        by_cell[(r["model"], r["cotenant"], r["load"])][r["arm"]].append(r)
    cells = sorted(k for k, v in by_cell.items() if "typed" in v and "yield11" in v)
    rows = []
    etas, ratios, dm_deltas = [], [], []
    tp = tn = fp = fn = 0
    for m, ct, L in cells:
        t_rs = by_cell[(m, ct, L)]["typed"]
        y_rs = by_cell[(m, ct, L)]["yield11"]
        p99_t = float(np.mean([x["ct_p99"] for x in t_rs]))
        p99_y = float(np.mean([x["ct_p99"] for x in y_rs]))
        ratio = p99_y / max(p99_t, 1e-9)
        dm_t = float(np.mean([100 * x["ct_dmiss1.5"] for x in t_rs]))
        dm_y = float(np.mean([100 * x["ct_dmiss1.5"] for x in y_rs]))
        miss_t = float(np.mean([100 * x["miss"] for x in t_rs]))
        miss_y = float(np.mean([100 * x["miss"] for x in y_rs]))
        eta = y_rs[0]["eta_tail"]; rho = y_rs[0]["rho_eff"]; pred = bool(y_rs[0]["pred_benefit"])
        obs = bool(ratio <= 0.90)
        if pred and obs: tp += 1
        elif (not pred) and (not obs): tn += 1
        elif pred and (not obs): fp += 1
        else: fn += 1
        etas.append(eta); ratios.append(ratio); dm_deltas.append(dm_y - dm_t)
        rows.append(dict(model=m, cotenant=ct, load=L, eta_tail=eta, rho_eff=rho, pred_benefit=pred,
                         p99_typed=round(p99_t, 2), p99_yield=round(p99_y, 2), p99_ratio=round(ratio, 3),
                         obs_p99_benefit=obs, dmiss15_typed=round(dm_t, 1), dmiss15_yield=round(dm_y, 1),
                         miss_typed=round(miss_t, 2), miss_yield=round(miss_y, 2)))
    sp_r, sp_p = spearmanr(etas, ratios) if len(etas) >= 3 else (float("nan"), float("nan"))
    return dict(
        n_cells=len(rows),
        accuracy=f"{tp + tn}/{len(rows)}",
        confusion=dict(tp=tp, tn=tn, fp=fp, fn=fn),
        spearman_eta_vs_p99_ratio=dict(rho=round(float(sp_r), 3), p=float(sp_p)),
        mean_p99_ratio_pred_true=round(float(np.mean([x["p99_ratio"] for x in rows if x["pred_benefit"]])), 3) if any(x["pred_benefit"] for x in rows) else None,
        mean_p99_ratio_pred_false=round(float(np.mean([x["p99_ratio"] for x in rows if not x["pred_benefit"]])), 3) if any(not x["pred_benefit"] for x in rows) else None,
        cells=rows,
    )


def analyze_dram_hog():
    path = os.path.join(R, "r28_dram_hog_cells.jsonl")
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
        rr = float(np.mean([x["mem_rel"] for x in by_m[m]["gpur"]]))
        rd = float(np.mean([x["mem_rel"] for x in by_m[m]["gpud"]]))

        delta_pct = (gd - gr) / max(gr, 1e-9) * 100.0
        diffs.append(gd - gr)
        rows.append(dict(model=m, gpur_gbps=round(gr, 3), gpud_gbps=round(gd, 3),
                         gpur_rel=round(rr, 4), gpud_rel=round(rd, 4), gpud_over_gpur_pct=round(delta_pct, 2),
                         gpur_miss=round(100 * float(np.mean([x["miss"] for x in by_m[m]["gpur"]])), 2),
                         gpud_miss=round(100 * float(np.mean([x["miss"] for x in by_m[m]["gpud"]])), 2)))
    return dict(
        n_models=len(rows),
        gpud_higher_bw=f"{sum(d > 0 for d in diffs)}/{len(diffs)}",
        mean_gpud_over_gpur_pct=round(float(np.mean([x["gpud_over_gpur_pct"] for x in rows])), 2) if rows else None,
        wilcoxon_two_sided_p=wtest(diffs, "two-sided") if rows else 1.0,
        per_model=rows,
    )


def audit_outputs():
    ref = {}
    yld_recs = []
    total_done = 0
    for tdir in ("traces_r28_dvfs_sat", "traces_r28_overload"):
        full_d = os.path.join(HERE, tdir)
        if not os.path.isdir(full_d):
            continue
        for fp in sorted(glob.glob(os.path.join(full_d, "*.json.gz"))):
            tr = json.load(gzip.open(fp, "rt"))
            m = tr["args"]["model"]
            for r in tr["records"]:
                if r.get("dropped") or r.get("result") is None:
                    continue
                total_done += 1
                cfg = r["cfg"]
                pl = cfg.split("-")[0]
                img = r["img"]
                res = r["result"]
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
    calib = json.load(open(os.path.join(R, "r28_calib.json")))
    out = dict(
        calib=dict(
            clocks=calib["clocks"],
            fixed_design=calib["fixed_design"],
            neigh={k: v["alone"] | dict(spec=v["spec"], d15_ms=v["d15_ms"], d20_ms=v["d20_ms"], period_ms=v["period_ms"])
                   for k, v in calib["neigh"].items()},
            sat_dvfs={k: dict(sat_1020=v["sat_1020"], sat_dvfs=v["sat_dvfs"], frac=v["frac"],
                              iso_gpur_gpu_mhz=v.get("iso_gpur_gpu_mhz"),
                              iso_gpur_G50_active_ms=v.get("iso_gpur_G50_active_ms"),
                              iso_gpur_G90_active_ms=v.get("iso_gpur_G90_active_ms"))
                      for k, v in calib["sat_dvfs"].items()},
            be=calib["be"],
        ),
        overload_polling_fix=analyze_overload(),
        dvfs_sat_timeline=analyze_dvfs_sat(calib),
        be_engine_generalization=analyze_be_gen(),
        analytical_pred_rule=analyze_pred_rule(),
        dram_hog_control=analyze_dram_hog(),
        output_audit=audit_outputs(),
    )
    with open(os.path.join(R, "r28_summary.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
