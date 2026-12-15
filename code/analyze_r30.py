import glob, gzip, json, math, os
from collections import defaultdict


T_95_1S = {
    1: 6.3138, 2: 2.9200, 3: 2.3534, 4: 2.1318, 5: 2.0150, 6: 1.9432, 7: 1.8946, 8: 1.8595,
    9: 1.8331, 10: 1.8125, 11: 1.7959, 12: 1.7823, 13: 1.7709, 14: 1.7613, 15: 1.7531,
    16: 1.7459, 17: 1.7396, 18: 1.7341, 19: 1.7291, 20: 1.7247, 21: 1.7207, 22: 1.7171,
    23: 1.7139, 24: 1.7109, 25: 1.7081, 26: 1.7056, 27: 1.7033, 28: 1.7011, 29: 1.6991, 30: 1.6973,
}
T_95_2S = {
    1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706, 6: 2.4469, 7: 2.3646, 8: 2.3060,
    9: 2.2622, 10: 2.2281, 11: 2.2010, 12: 2.1788, 13: 2.1604, 14: 2.1448, 15: 2.1314,
    16: 2.1199, 17: 2.1098, 18: 2.1009, 19: 2.0930, 20: 2.0860, 21: 2.0796, 22: 2.0739,
    23: 2.0687, 24: 2.0639, 25: 2.0595, 26: 2.0555, 27: 2.0518, 28: 2.0484, 29: 2.0452, 30: 2.0423,
}


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _std(xs):
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def t_ucb95(xs):
    n = len(xs)
    if n < 2:
        return _mean(xs)
    tcrit = T_95_1S.get(n - 1, 1.6449)
    return _mean(xs) + tcrit * _std(xs) / math.sqrt(n)


def t_ci95(xs):
    n = len(xs)
    if n < 2:
        m = _mean(xs)
        return (m, m)
    tcrit = T_95_2S.get(n - 1, 1.96)
    hw = tcrit * _std(xs) / math.sqrt(n)
    m = _mean(xs)
    return (m - hw, m + hw)


def wilcoxon_exact_less(diffs, pratt=False):

    if pratt:
        abs_d = [abs(x) for x in diffs]
        order = sorted(range(len(abs_d)), key=lambda i: abs_d[i])
        ranks = [0.0] * len(abs_d)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and abs(abs_d[order[j + 1]] - abs_d[order[i]]) < 1e-12:
                j += 1
            r = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[order[k]] = r
            i = j + 1

        nz = [i for i, x in enumerate(diffs) if abs(x) >= 1e-12]
        if not nz:
            return 1.0

        if len(nz) < len(diffs):
            n = len(diffs)
            n_zero = n - len(nz)
            w_plus = sum(ranks[i] for i in nz if diffs[i] > 0)
            mu = (n * (n + 1) - n_zero * (n_zero + 1)) / 4.0
            var = (n * (n + 1) * (2 * n + 1) - n_zero * (n_zero + 1) * (2 * n_zero + 1)) / 24.0
            if var <= 0:
                return 1.0
            z = (w_plus - mu + 0.5) / math.sqrt(var)
            return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    nz = [x for x in diffs if abs(x) >= 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    abs_d = [abs(x) for x in nz]
    order = sorted(range(n), key=lambda i: abs_d[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_d[order[j + 1]] - abs_d[order[i]]) < 1e-12:
            j += 1
        r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = r
        i = j + 1
    w_plus = sum(ranks[i] for i in range(n) if nz[i] > 0)

    if n <= 25 and all(abs(2 * r - round(2 * r)) < 1e-9 for r in ranks):
        r2 = [int(round(2 * r)) for r in ranks]
        target = int(round(2 * w_plus))
        dp = {0: 1}
        for rk in r2:
            ndp = defaultdict(int)
            for s, c in dp.items():
                ndp[s] += c
                ndp[s + rk] += c
            dp = ndp
        fav = sum(c for s, c in dp.items() if s <= target)
        return fav / (2 ** n)
    mu = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0
    z = (w_plus - mu + 0.5) / math.sqrt(var)
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def wilcoxon_exact_two_sided(diffs):
    p_less = wilcoxon_exact_less(diffs)
    p_more = wilcoxon_exact_less([-x for x in diffs])
    return min(1.0, 2.0 * min(p_less, p_more))


def holm(pdict):
    items = sorted(pdict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    prev = 0.0
    for idx, (k, p) in enumerate(items):
        val = min(1.0, max(prev, (m - idx) * p))
        adj[k] = val
        prev = val
    return adj


def paired_test(rows_a, rows_b, key, margin=0.0, scale=100.0, pratt=False):

    by_a = {(r["model"], r["seed"]): r for r in rows_a}
    by_b = {(r["model"], r["seed"]): r for r in rows_b}
    common = sorted(set(by_a) & set(by_b))
    diffs = [(by_b[k][key] - by_a[k][key]) * scale for k in common]
    shifted = [d - margin for d in diffs]
    p_run = wilcoxon_exact_less(shifted, pratt=pratt)
    p_run_2s = wilcoxon_exact_two_sided(diffs)


    by_m = defaultdict(list)
    for k, d in zip(common, diffs):
        by_m[k[0]].append(d)
    models = sorted(by_m)
    mdiffs = [_mean(by_m[m]) for m in models]
    mshifted = [d - margin for d in mdiffs]
    p_mod = wilcoxon_exact_less(mshifted, pratt=pratt)
    p_mod_2s = wilcoxon_exact_two_sided(mdiffs)

    ci_r = t_ci95(diffs)
    ci_m = t_ci95(mdiffs)
    return dict(
        n_runs=len(diffs), n_models=len(mdiffs),
        mean_diff=round(_mean(diffs), 4),
        run_wins=sum(1 for d in diffs if d < margin - 1e-12),
        model_wins=sum(1 for d in mdiffs if d < margin - 1e-12),
        run_p=p_run, run_p_2s=p_run_2s,
        run_ucb95=round(t_ucb95(diffs), 4),
        run_ci95=[round(ci_r[0], 4), round(ci_r[1], 4)],
        model_p=p_mod, model_p_2s=p_mod_2s,
        model_ucb95=round(t_ucb95(mdiffs), 4),
        model_ci95=[round(ci_m[0], 4), round(ci_m[1], 4)],
    )


def audit_traces(tdir):

    files = sorted(glob.glob(f"{tdir}/*.json.gz"))
    ref_gpur = {}
    ref_gpud = {}
    total_done = 0
    total_yld = 0
    cross_ok = 0
    internal_ok = 0
    mismatches = 0
    delayed_gt_01 = 0
    per_arm_tel = defaultdict(lambda: dict(n=0, p_w=[], t_max=[], mem_max=[], thr=0, cap=0))


    traces_meta = []
    for f in files:
        tr = json.load(gzip.open(f, "rt"))
        m = tr["model"]; rt = tr.get("runtime", "")
        recs = tr["records"]
        traces_meta.append((f, m, rt))
        tel = tr.get("telemetry", [])
        pa = per_arm_tel[rt]
        pa["n"] += 1
        pw = [s["power_w"] for s in tel if s.get("power_w") is not None]
        tm = [s["temp_c"] for s in tel if s.get("temp_c") is not None]
        mm = [s["mem_used_mb"] for s in tel if s.get("mem_used_mb") is not None]
        if pw: pa["p_w"].append(_mean(pw))
        if tm: pa["t_max"].append(max(tm))
        if mm: pa["mem_max"].append(max(mm))
        pa["thr"] += sum(1 for s in tel if s.get("throttled"))
        pa["cap"] += sum(1 for s in tel if s.get("clock_cap"))

        for r in recs:
            if r.get("dropped"):
                continue
            total_done += 1
            cfg = r.get("cfg", "")
            img = r.get("img")
            out = r.get("out")
            if img is None or out is None:
                continue
            is_yld = cfg.endswith("+y") or rt in ("comity-full", "comity-nowait", "comity-reactive")
            if rt in ("fixed-no-yield", "mps-low") and cfg.startswith("gpur-"):
                ref_gpur.setdefault((m, img), out)
            elif rt in ("fixed-no-yield", "mps-low") and cfg.startswith("gpud-"):
                ref_gpud.setdefault((m, img), out)
            elif rt == "comity-nowait" and cfg.startswith("gpur-"):

                ref_gpur.setdefault((m, img), out)


    seen_int = {}
    for f in files:
        tr = json.load(gzip.open(f, "rt"))
        m = tr["model"]; rt = tr.get("runtime", "")
        if rt not in ("comity-full", "comity-reactive"):
            continue
        for r in tr["records"]:
            if r.get("dropped"):
                continue
            cfg = r.get("cfg", "")
            img = r.get("img")
            out = r.get("out")
            if not cfg.startswith("gpur-") or img is None or out is None:
                continue
            total_yld += 1
            st = r.get("stages", {})
            if "gate0" in st and "gate" in st and (st["gate"] - st["gate0"]) > 1e-4:
                delayed_gt_01 += 1
            if (m, img) in ref_gpur:
                if out == ref_gpur[(m, img)]:
                    cross_ok += 1
                else:
                    mismatches += 1
            else:
                prev = seen_int.setdefault((m, img), out)
                if out == prev:
                    internal_ok += 1
                else:
                    mismatches += 1

    tel_sum = {}
    for rt, pa in per_arm_tel.items():
        tel_sum[rt] = dict(
            runs=pa["n"],
            power_w_mean=round(_mean(pa["p_w"]), 2),
            temp_max_c=round(max(pa["t_max"]), 1) if pa["t_max"] else None,
            mem_max_gb=round(max(pa["mem_max"]) / 1024.0, 2) if pa["mem_max"] else None,
            throttle_events=pa["thr"],
            clock_cap_events=pa["cap"],
        )
    return dict(
        trace_files=len(files),
        completed_requests=total_done,
        yielding_requests=total_yld,
        cross_compared_ok=cross_ok,
        internal_only_ok=internal_ok,
        mismatches=mismatches,
        delayed_gt_0_1ms=delayed_gt_01,
        telemetry_by_arm=tel_sum,
    )


def summarize_arm(sub):
    if not sub:
        return {}
    return dict(
        n=len(sub),
        dmiss_period_pct=round(100.0 * _mean([r["dmiss_period_mean"] for r in sub]), 3),
        r99_podgov=round(_mean([r["r99_podgov_mean"] for r in sub]), 4),
        miss_pct=round(100.0 * _mean([r["miss"] for r in sub]), 3),
        runs_le_2pct=sum(1 for r in sub if r["miss"] <= 0.02 + 1e-12),
        gpu_mhz=round(_mean([r["gpu_mhz_mean"] for r in sub]), 1),
        be_gpu_thr=round(_mean([r["be_gpu_thr"] for r in sub if r.get("be_gpu_thr") is not None]), 4),
        fallbacks=round(_mean([r["fallbacks"] for r in sub]), 2),
        power_w=round(_mean([r["power_w"] for r in sub]), 2),
        tracker_cpu_ms=round(_mean([r["tracker_cpu_ms"] for r in sub if r.get("tracker_cpu_ms") is not None]), 1),
    )


def main():
    cal = json.load(open("results/r30_calib.json"))
    rows = [json.loads(l) for l in open("results/r30_admit_stats.jsonl")]
    admitted = cal["admitted_models"]
    refused = cal["refused_models"]
    all9 = admitted + refused

    adm_rows = [r for r in rows if r["model"] in admitted]
    ref_rows = [r for r in rows if r["model"] in refused]

    by_rt_adm = defaultdict(list)
    for r in adm_rows:
        by_rt_adm[r["rt"]].append(r)


    deploy_tests = {
        "H1a_dP_vs_fix": paired_test(by_rt_adm["fixed-no-yield"], by_rt_adm["comity-full"], "dmiss_period_mean", margin=0.0),
        "H1b_dP_vs_nowait": paired_test(by_rt_adm["comity-nowait"], by_rt_adm["comity-full"], "dmiss_period_mean", margin=0.0),
        "H2b_miss_vs_fix_1pt": paired_test(by_rt_adm["fixed-no-yield"], by_rt_adm["comity-full"], "miss", margin=1.0),
    }

    mech_tests = {
        "H1c_dP_vs_reactive": paired_test(by_rt_adm["comity-reactive"], by_rt_adm["comity-full"], "dmiss_period_mean", margin=0.0),
        "H2a_miss_vs_nowait_1pt": paired_test(by_rt_adm["comity-nowait"], by_rt_adm["comity-full"], "miss", margin=1.0),
    }
    for fam in (deploy_tests, mech_tests):
        hr = holm({k: v["run_p"] for k, v in fam.items()})
        hm = holm({k: v["model_p"] for k, v in fam.items()})
        for k in fam:
            fam[k]["run_p_holm"] = hr[k]
            fam[k]["model_p_holm"] = hm[k]
    raw_tests = {**deploy_tests, **mech_tests}
    hr5 = holm({k: v["run_p"] for k, v in raw_tests.items()})
    hm5 = holm({k: v["model_p"] for k, v in raw_tests.items()})
    for k in raw_tests:
        raw_tests[k]["run_p_holm5"] = hr5[k]
        raw_tests[k]["model_p_holm5"] = hm5[k]


    sec_adm = {
        "r99_full_vs_fix": paired_test(by_rt_adm["fixed-no-yield"], by_rt_adm["comity-full"], "r99_podgov_mean", scale=1.0),
        "r99_full_vs_nowait": paired_test(by_rt_adm["comity-nowait"], by_rt_adm["comity-full"], "r99_podgov_mean", scale=1.0),
        "r99_full_vs_reactive": paired_test(by_rt_adm["comity-reactive"], by_rt_adm["comity-full"], "r99_podgov_mean", scale=1.0),
        "dP_reactive_vs_nowait": paired_test(by_rt_adm["comity-nowait"], by_rt_adm["comity-reactive"], "dmiss_period_mean"),
        "dP_mps_vs_fix": paired_test(by_rt_adm["fixed-no-yield"], by_rt_adm["mps-low"], "dmiss_period_mean"),
        "dP_mps_vs_full": paired_test(by_rt_adm["comity-full"], by_rt_adm["mps-low"], "dmiss_period_mean"),
        "miss_mps_vs_fix": paired_test(by_rt_adm["fixed-no-yield"], by_rt_adm["mps-low"], "miss"),
        "miss_mps_vs_full": paired_test(by_rt_adm["comity-full"], by_rt_adm["mps-low"], "miss"),
        "r99_mps_vs_fix": paired_test(by_rt_adm["fixed-no-yield"], by_rt_adm["mps-low"], "r99_podgov_mean", scale=1.0),
        "r99_mps_vs_full": paired_test(by_rt_adm["comity-full"], by_rt_adm["mps-low"], "r99_podgov_mean", scale=1.0),
    }


    all9_fix = [r for r in rows if r["rt"] == "fixed-no-yield"]
    all9_pol = [r for r in adm_rows if r["rt"] == "comity-full"] + [r for r in ref_rows if r["rt"] == "fixed-no-yield"]
    all9_mps = [r for r in rows if r["rt"] == "mps-low"]
    all9_unscreened = [r for r in rows if r["rt"] == "comity-full"]
    all9_tests = {
        "policy_dP_vs_fix": paired_test(all9_fix, all9_pol, "dmiss_period_mean", pratt=False),
        "policy_dP_vs_fix_pratt": paired_test(all9_fix, all9_pol, "dmiss_period_mean", pratt=True),
        "policy_miss_vs_fix_1pt": paired_test(all9_fix, all9_pol, "miss", margin=1.0, pratt=False),
        "mps_all9_dP_vs_fix": paired_test(all9_fix, all9_mps, "dmiss_period_mean"),
        "mps_all9_miss_vs_fix": paired_test(all9_fix, all9_mps, "miss"),
    }


    per_model = {}
    for m in all9:
        per_model[m] = {"admitted": m in admitted, "lam_op": cal["admission"][m]["lam_op"], "frac": cal["admission"][m]["frac"]}
        for rt in ("fixed-no-yield", "comity-nowait", "comity-reactive", "comity-full", "mps-low"):
            sub = [r for r in rows if r["model"] == m and r["rt"] == rt]
            if sub:
                per_model[m][rt] = summarize_arm(sub)


    per_neigh = {}
    for nb in ("lat_t1", "lat_t2", "lat_t3", "lat_t4"):
        per_neigh[nb] = {}
        for rt in ("fixed-no-yield", "comity-nowait", "comity-reactive", "comity-full", "mps-low"):
            vals_dp, vals_r99 = [], []
            for r in by_rt_adm[rt]:
                for k, pv in r["per_phase"].items():
                    if pv["nb"] == nb:
                        vals_dp.append(100.0 * pv["dmiss_period"])
                        if pv["r99_podgov"] is not None:
                            vals_r99.append(pv["r99_podgov"])
            per_neigh[nb][rt] = dict(n=len(vals_dp), dP_pct=round(_mean(vals_dp), 2), r99=round(_mean(vals_r99), 3))

    audit = audit_traces("traces_r30_admit")

    out = dict(
        admitted_models=admitted,
        refused_models=refused,
        calib_neigh={k: dict(spec=v["spec"], period_ms=v["period_ms"], p50=v["alone"]["p50"],
                             p99=v["alone"]["p99"], gpu_mhz=v["alone"]["gpu_mhz"],
                             dmiss_period=v["alone"]["dmiss_period"])
                     for k, v in cal["neigh"].items()},
        admitted_arms={rt: summarize_arm(by_rt_adm[rt]) for rt in ("fixed-no-yield", "comity-nowait", "comity-reactive", "comity-full", "mps-low")},
        refused_arms={rt: summarize_arm([r for r in ref_rows if r["rt"] == rt]) for rt in ("fixed-no-yield", "comity-full", "mps-low")},
        all9_arms={
            "fixed-no-yield": summarize_arm(all9_fix),
            "comity-policy": summarize_arm(all9_pol),
            "comity-unscreened": summarize_arm(all9_unscreened),
            "mps-low": summarize_arm(all9_mps),
        },
        primary_holm_admitted=raw_tests,
        secondary_admitted=sec_adm,
        all9_policy_tests=all9_tests,
        per_model=per_model,
        per_neighbour_admitted=per_neigh,
        output_audit=audit,
    )
    with open("results/r30_summary.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print("=== Plan R30 Summary ===")
    print("Admitted:", admitted, "| Refused:", refused)
    for rt, st in out["admitted_arms"].items():
        print(f"  ADM {rt:16s}: D=P={st['dmiss_period_pct']:5.2f}% r99={st['r99_podgov']:.3f}x own={st['miss_pct']:5.2f}% <=2%={st['runs_le_2pct']}/{st['n']} MHz={st['gpu_mhz']} BE={st['be_gpu_thr']}")
    for rt, st in out["all9_arms"].items():
        print(f"  ALL9 {rt:17s}: D=P={st['dmiss_period_pct']:5.2f}% r99={st['r99_podgov']:.3f}x own={st['miss_pct']:5.2f}% <=2%={st['runs_le_2pct']}/{st['n']}")
    print("Primary Holm (Admitted):")
    for k, v in raw_tests.items():
        print(f"  {k:22s}: diff={v['mean_diff']:+.3f} run_pH={v['run_p_holm']:.2e} (wins {v['run_wins']}/{v['n_runs']}, UCB={v['run_ucb95']:+.3f}) | mod_pH={v['model_p_holm']:.4f} (wins {v['model_wins']}/{v['n_models']}, UCB={v['model_ucb95']:+.3f})")
    print("Output audit:", {k: audit[k] for k in ("trace_files", "completed_requests", "yielding_requests", "cross_compared_ok", "internal_only_ok", "mismatches", "delayed_gt_0_1ms")})


if __name__ == "__main__":
    main()
