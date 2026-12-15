import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
R = next(d for d in (os.path.join(HERE, "results"), os.path.join(HERE, "..", "code", "results"),
                     os.path.join(HERE, "..", "..", "..", "..", "code", "results")) if os.path.isdir(d))
SUMMARY_PATH = os.path.join(R, "r28_summary.json")
CALIB_PATH = os.path.join(R, "r28_calib.json")

NICE = {
    "mobilenetv3_small": "MobileNetV3-Small",
    "efficientnet_lite0": "EfficientNet-Lite0",
    "deit_tiny": "DeiT-Tiny",
    "yolov8n": "YOLOv8n",
    "yolo11n": "YOLO11n",
    "yolo11n_seg": "YOLO11n-seg",
    "yolov8s": "YOLOv8s",
    "yolo11s": "YOLO11s",
    "yolov8n_seg": "YOLOv8n-seg",
}
ADMITTED7 = ("mobilenetv3_small", "efficientnet_lite0", "deit_tiny", "yolov8n", "yolo11n", "yolov8s", "yolo11s")
SEG2 = ("yolo11n_seg", "yolov8n_seg")


def f(x, d=2):
    return "--" if x is None else f"{x:.{d}f}"


def pmath(p):
    if p is None:
        return "\\text{--}"
    if p >= 0.001:
        return f"{p:.4f}" if p < 0.01 else (f"{p:.3f}" if p < 0.1 else f"{p:.2f}")
    m, e = f"{p:.1e}".split("e")
    return f"{m}{{\\times}}10^{{{int(e)}}}"


def build():
    S = json.load(open(SUMMARY_PATH, encoding="utf-8"))
    C = json.load(open(CALIB_PATH, encoding="utf-8"))
    T = {}


    nb_rows = []
    for k in ("lat_d1", "lat_d2", "lat_h1", "lat_h4"):
        v = S["calib"]["neigh"][k]
        eng, hz = v["spec"].split(":")
        nb_rows.append(
            f"\\textsf{{{k.replace('_', '\\_')}}} & {NICE.get(eng.replace('_fp16', ''), eng)} & {hz} & "
            f"{f(v['podgov_gpu_mhz'], 0)} & {f(v['podgov_p99'], 2)} & "
            f"{f(100 * v['podgov_dmiss15'], 1)} & {f(100 * v['podgov_dmiss20'], 1)} & "
            f"{f(100 * v['podgov_dmiss_period'], 1)}\\\\"
        )
    for k in ("lat_n2", "lat_n4"):
        v = C["unseen_neigh"][k]
        r = v["podgov_alone"]
        eng, hz = v["spec"].split(":")
        eng_clean = eng.replace("_fp16", " FP16").replace("_fp32", " FP32")
        for mk, mv in NICE.items():
            eng_clean = eng_clean.replace(mk, mv)
        nb_rows.append(
            f"\\textsf{{{k.replace('_', '\\_')}}}$^{{a}}$ & {eng_clean} & {hz} & "
            f"{f(r['gpu_mhz'], 0)} & {f(r['p99'], 2)} & -- & -- & {f(100 * r['dmiss_period'], 1)}\\\\"
        )
    T["calib"] = (
        "\\begin{table}[!t]\n"
        "\\caption{Step~0 calibration under stock \\texttt{nvhost\\_podgov} (\\texttt{r28\\_calib.json}): periodic "
        "neighbours running alone, separating idle DVFS down-clocking from co-location interference. "
        "Alone late shares past $1.5\\times$ and $2.0\\times$ 1020~MHz p99 (Late$_{1.5}$, Late$_{2.0}$) reach "
        "44.9--82.7\\% on three down-clocked neighbours while natural period misses ($D=P$) stay 0.0\\% on all six. "
        "$^{a}$Added for the analytical-criterion test (no 1020~MHz deadline in \\texttt{r24\\_neigh.json}).}\n"
        "\\label{tab:r28calib}\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{2.4pt}\n"
        "\\begin{tabular}{@{}llrrrrrr@{}}\n\\toprule\n"
        "Label & Engine & Hz & MHz & p99 & Late$_{1.5}$ & Late$_{2.0}$ & $D{=}P$\\\\\n\\midrule\n"
        + "\n".join(nb_rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )


    ov = S["overload_polling_fix"]
    ov_rows = []
    for key, lab in (
        ("fixed-no-yield", "Fixed design, no yield"),
        ("comity-pypoll", "R27 Python 2~kHz polling (\\textsf{comity-pypoll})"),
        ("comity-full", "R28 zero-GIL C tracker (\\textsf{comity-full})"),
    ):
        a = ov["arms"][key]
        ov_rows.append(
            f"{lab} & {f(a['miss_pct'], 2)} & {f(a['phase5_miss_pct'], 2)} & "
            f"{f(a['dmiss15_pct'], 1)} & {f(a['dmiss_period_pct'], 2)} & "
            f"{f(a['tracker_cpu_ms'], 1)} & {f(a['fallbacks'], 1)}\\\\"
        )
    T["overload"] = (
        "\\begin{table*}[!t]\n"
        "\\caption{Part~R28-1 causal polling-fix verification on MobileNetV3-Small at the original R27 1020~MHz "
        "overload rate (1200~req/s, Phase~5 at 960~req/s, seeds 51--55, \\texttt{r28\\_overload\\_stats.jsonl}). "
        "Replacing 2~kHz Python GIL polling (\\textsf{comity-pypoll}) with active-gated native C tracking "
        "(\\textsf{libbusytrack.so}) cut tracker CPU 5.3-fold (2832 to 532~ms) and lowered own SLO misses in all "
        f"5 of 5 seeds by 3.59~points (P1 one-sided Wilcoxon $p={pmath(ov['P1_cf_vs_pypoll_miss_less'])}$), "
        "removing 52\\% of the overload regression while further reducing neighbour late jobs.}\n"
        "\\label{tab:r28overload}\n\\centering\n\\footnotesize\n"
        "\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\n"
        "Arm (5 seeds, MobileNetV3-Small at 1200~req/s) & Own (\\%) & Ph.~5 (\\%) & Late$_{1.5}$ (\\%) & $D{=}P$ (\\%) & Track CPU (ms) & Fallb.\\\\\n\\midrule\n"
        + "\n".join(ov_rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
    )


    ds = S["dvfs_sat_timeline"]
    a7 = ds["admitted7"]
    pol = ds["policies_all9"]
    ph = ds["primary_holm"]
    tl_rows = [
        f"Fixed design, no yield (7 admitted) & {ds['n_runs_admitted7']} & {f(a7['no_yield']['dmiss15_pct'], 1)} & "
        f"{f(a7['no_yield']['dmiss20_pct'], 1)} & {f(a7['no_yield']['dmiss_period_pct'], 2)} & "
        f"{f(a7['no_yield']['r99'], 2)} & {f(a7['no_yield']['miss_pct'], 2)} & {a7['no_yield']['runs_le_2pct']}\\\\",
        f"Zero-GIL Comity (\\textsf{{comity-full}}, 7 admitted) & {ds['n_runs_admitted7']} & {f(a7['comity_full']['dmiss15_pct'], 1)} & "
        f"{f(a7['comity_full']['dmiss20_pct'], 1)} & {f(a7['comity_full']['dmiss_period_pct'], 2)} & "
        f"{f(a7['comity_full']['r99'], 2)} & {f(a7['comity_full']['miss_pct'], 2)} & {a7['comity_full']['runs_le_2pct']}\\\\",
        "\\midrule",
        f"Fixed design, no yield (all 9 models) & {ds['n_runs_all9']} & {f(pol['fixed_no_yield']['dmiss15_pct'], 1)} & "
        f"{f(pol['fixed_no_yield']['dmiss20_pct'], 1)} & {f(pol['fixed_no_yield']['dmiss_period_pct'], 2)} & "
        f"{f(pol['fixed_no_yield']['r99'], 2)} & {f(pol['fixed_no_yield']['miss_pct'], 2)} & {pol['fixed_no_yield']['runs_le_2pct']}\\\\",
        f"p99 check + zero-GIL Comity (all 9) & {ds['n_runs_all9']} & {f(pol['check_gated']['dmiss15_pct'], 1)} & "
        f"{f(pol['check_gated']['dmiss20_pct'], 1)} & {f(pol['check_gated']['dmiss_period_pct'], 2)} & "
        f"{f(pol['check_gated']['r99'], 2)} & {f(pol['check_gated']['miss_pct'], 2)} & {pol['check_gated']['runs_le_2pct']}\\\\",
        f"Zero-GIL Comity, all 9 models & {ds['n_runs_all9']} & {f(pol['yield_all']['dmiss15_pct'], 1)} & "
        f"{f(pol['yield_all']['dmiss20_pct'], 1)} & {f(pol['yield_all']['dmiss_period_pct'], 2)} & "
        f"{f(pol['yield_all']['r99'], 2)} & {f(pol['yield_all']['miss_pct'], 2)} & {pol['yield_all']['runs_le_2pct']}\\\\",
    ]
    T["tl"] = (
        "\\begin{table*}[!t]\n"
        "\\caption{Part~R28-2 five-seed sustainable stock-DVFS timelines across all nine models (seeds 51--55, "
        "\\texttt{r28\\_dvfs\\_sat\\_stats.jsonl}). Late$_{1.5}$, Late$_{2.0}$, and $D{=}P$: periodic-neighbour jobs "
        "past $1.5\\times$ and $2.0\\times$ 1020~MHz p99 alone and past the natural frame period (\\%). All three "
        f"Holm-adjusted primary hypotheses hold: H1 $p_{{\\mathrm{{H}}}}={pmath(ph['H1_dmiss15_admitted7']['p_holm'])}$ "
        f"(34/35 runs, 7/7 models), H2 (1-pt non-inf.) $+0.58$~pp, $p_{{\\mathrm{{H}}}}={ph['H2_own_miss_noninf_1pt']['p_holm']:.4f}$ "
        f"(run-level one-sided 95\\% UCB $+0.86$~pp, 7-model cluster UCB $+1.05$~pp), and H3 "
        f"$p_{{\\mathrm{{H}}}}={pmath(ph['H3_policy_check_all9']['p_holm'])}$ (Pratt $p={pmath(ph['H3_policy_check_all9']['p_pratt'])}$). "
        f"Secondary endpoints on the 7 admitted models: Late$_{{2.0}}$ $p={pmath(a7['p_dmiss20'])}$, "
        f"$D{{=}}P$ $p={pmath(a7['p_dmiss_period'])}$ (27/35 runs), p99 ratio $p={pmath(a7['p_r99'])}$.}}\n"
        "\\label{tab:r28tl}\n\\centering\n\\footnotesize\n"
        "\\begin{tabular}{@{}lrrrrrrr@{}}\n\\toprule\n"
        "Policy / arm & Runs & Late$_{1.5}$ & Late$_{2.0}$ & $D{=}P$ & p99 / alone & Own (\\%) & $\\leq$2\\%\\\\\n\\midrule\n"
        + "\n".join(tl_rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
    )


    pm = ds["per_model"]
    exact_miss = {}
    ds_jsonl = os.path.join(R, "r28_dvfs_sat_stats.jsonl")
    if os.path.exists(ds_jsonl):
        from collections import defaultdict
        by_mr = defaultdict(list)
        for line in open(ds_jsonl, encoding="utf-8"):
            r = json.loads(line)
            by_mr[(r["model"], r["rt"])].append(r["miss"] * 100.0)
        for k, vals in by_mr.items():
            exact_miss[k] = sum(vals) / len(vals)
    mrows = []
    for m in ADMITTED7 + SEG2:
        v0 = pm[m]["fixed-no-yield"]
        v1 = pm[m]["comity-full"]
        m0_ex = exact_miss.get((m, "fixed-no-yield"), v0["miss_pct"])
        m1_ex = exact_miss.get((m, "comity-full"), v1["miss_pct"])
        sc = S["calib"]["sat_dvfs"][m]
        rate_s = f"{sc['sat_dvfs']:.0f}" if sc["frac"] == 1.0 else f"{sc['sat_dvfs']:.0f} ({sc['frac']:.2f}$\\times$)"
        mrows.append(
            f"{NICE[m]} & {rate_s} & "
            f"{f(v0['dmiss15_pct'], 1)} / {f(v0['dmiss_period_pct'], 2)} / {f(m0_ex, 2)} & "
            f"{f(v1['dmiss15_pct'], 1)} / {f(v1['dmiss_period_pct'], 2)} / {f(m1_ex, 2)} & "
            f"{f(v1['tracker_cpu_ms'], 0)} & {f(v1['gpu_mhz'], 0)} & {f(v1['power_w'], 1)}\\\\"
        )
    T["model"] = (
        "\\begin{table*}[!t]\n"
        "\\caption{Part~R28-2 per-model means over five seeds (51--55) at sustainable stock-DVFS saturation rates "
        "$\\lambda_{\\mathrm{sat}}^{\\mathrm{dvfs}}$: neighbour Late$_{1.5}$ (\\%) / natural period $D{=}P$ (\\%) / "
        "own SLO misses (\\%). Track: native C tracker thread CPU time over 72~s (0.37--0.71\\% of one core). "
        "MHz and W: mean GPU clock and board power under \\textsf{comity-full}.}\n"
        "\\label{tab:r28model}\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\begin{tabular}{@{}llccrrr@{}}\n\\toprule\n"
        "Model & $\\lambda_{\\mathrm{sat}}^{\\mathrm{dvfs}}$ & Fixed, no yield & Zero-GIL Comity & Track (ms) & MHz & W\\\\\n\\midrule\n"
        + "\n".join(mrows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
    )


    be = S["be_engine_generalization"]
    pr = S["analytical_pred_rule"]
    dh = S["dram_hog_control"]
    crows = [
        "\\multicolumn{5}{@{}l}{\\emph{Part R28-3a: Independent best-effort GPU engines} (10 frozen pairs $\\times$ 2 engines, 3 blocks)}\\\\",
        f"\\quad \\textsf{{yolo11n\\_fp32}} (new YOLO gen.) & 10 & \\cfg{{gpur}} {be['yolo11n_fp32']['gpur_wins']} & $+${f(be['yolo11n_fp32']['mean_gap_pct'], 2)}\\% & $p={pmath(be['yolo11n_fp32']['wilcoxon_p'])}$\\\\",
        f"\\quad \\textsf{{efficientnet\\_lite0\\_fp32}} (non-YOLO CNN) & 10 & \\cfg{{gpur}} {be['efficientnet_lite0_fp32']['gpur_wins']} & $+${f(be['efficientnet_lite0_fp32']['mean_gap_pct'], 2)}\\% & $p={pmath(be['efficientnet_lite0_fp32']['wilcoxon_p'])}$\\\\",
        f"\\quad Pooled independent GPU BE engines & 20 & \\cfg{{gpur}} {be['pooled']['gpur_wins']} & $+${f((be['yolo11n_fp32']['mean_gap_pct'] + be['efficientnet_lite0_fp32']['mean_gap_pct'])/2, 2)}\\% & $p={pmath(be['pooled']['wilcoxon_p'])}$\\\\",
        "\\midrule\\multicolumn{5}{@{}l}{\\emph{Part R28-3b: Zero-calibration analytical criterion} ($\\eta_{\\mathrm{tail}}<0.70$, $\\rho_{\\mathrm{eff}}\\leq0.65$, 12 cells)}\\\\",
        f"\\quad Predicted p99 benefit (\\textsf{{pred=True}}) & 6 & TP 0, FP 6 & ratio {f(pr['mean_p99_ratio_pred_true'], 3)}$\\times$ & Acc. {pr['accuracy']}\\\\",
        f"\\quad Predicted no p99 benefit (\\textsf{{pred=False}}) & 6 & TN 5, FN 1 & ratio {f(pr['mean_p99_ratio_pred_false'], 3)}$\\times$ & $\\rho={f(pr['spearman_eta_vs_p99_ratio']['rho'], 2)}$ ($p={pmath(pr['spearman_eta_vs_p99_ratio']['p'])}$)\\\\",
        "\\midrule\\multicolumn{5}{@{}l}{\\emph{Part R28-3c: Pure CPU LPDDR5 DRAM-hog control} (4-thread \\texttt{memhog}, 0\\% GPU, 4 blocks, \\cfg{gpur} over \\cfg{gpud})}\\\\",
    ]
    gpur_wins_dh = 0
    for r in dh["per_model"]:
        gpur_adv = (r["gpur_gbps"] - r["gpud_gbps"]) / max(r["gpud_gbps"], 1e-9) * 100.0
        if gpur_adv > 0:
            gpur_wins_dh += 1
        sg = "$+$" if gpur_adv >= 0 else "$-$"
        crows.append(
            f"\\quad {NICE[r['model']]} & 4 & \\cfg{{gpur}} {f(r['gpur_gbps'], 1)} vs \\cfg{{gpud}} {f(r['gpud_gbps'], 1)}~GB/s & "
            f"{sg}{f(abs(gpur_adv), 2)}\\% & miss {f(r['gpur_miss'], 1)} vs {f(r['gpud_miss'], 1)}\\%\\\\"
        )
    mean_gpur_adv = -dh["mean_gpud_over_gpur_pct"]
    crows.append(
        f"\\quad Pooled across 6 models (two-sided) & 6 & \\cfg{{gpur}} higher {gpur_wins_dh}/{len(dh['per_model'])} & $-${f(abs(mean_gpur_adv), 2)}\\% & $p={pmath(dh['wilcoxon_two_sided_p'])}$\\\\"
    )

    T["cells"] = (
        "\\begin{table*}[!t]\n"
        "\\caption{Part~R28-3 controlled generalization and mechanism evaluations under stock \\texttt{nvhost\\_podgov} "
        "(\\texttt{cells\\_r28.py}, \\texttt{analyze\\_r28.py}), using a consistent \\cfg{gpur}-over-\\cfg{gpud} sign "
        "convention across R28-3a and R28-3c (matching Fig.~\\ref{fig:r28dvfs}(b)). In R28-3a, \\cfg{gpur} leaves higher "
        "best-effort throughput than \\cfg{gpud} on both independent GPU engines (pooled 17/20, Wilcoxon $p=2.9{\\times}10^{-4}$). "
        "In R28-3b, the static isolated $\\eta_{\\mathrm{tail}}$ criterion scores 5/12 across 11 actual negatives and 1 actual "
        "positive under dynamic clocks. In R28-3c, next to a 43.9~GB/s CPU-only DRAM streamer (0\\% GPU), \\cfg{gpur} leaves "
        "more bandwidth in 4/6 models (mean $-1.00\\%$ from YOLOv8n's $-8.21\\%$ where \\cfg{gpur} missed 65.2\\%, $p=1.0$). "
        "Section~\\ref{sup:r29} repeats this control at matched zero-miss throughput.}\n"
        "\\label{tab:r28cells}\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\begin{tabular}{@{}lrlrr@{}}\n\\toprule\n"
        "Experiment / slice & Units & Primary outcome & Effect & Test / own miss\\\\\n\\midrule\n"
        + "\n".join(crows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
    )

    with open(os.path.join(HERE, "r28_tables.tex"), "w", encoding="utf-8") as out:
        for k, v in T.items():
            out.write(f"%%R28:{k}%%\n{v}")
    print("wrote r28_tables:", list(T))


if __name__ == "__main__":
    if os.path.exists(SUMMARY_PATH):
        build()
    else:
        print("waiting for", SUMMARY_PATH)
