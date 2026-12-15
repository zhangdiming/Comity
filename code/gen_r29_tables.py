import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
R = next(d for d in (os.path.join(HERE, "results"), os.path.join(HERE, "..", "code", "results"),
                     os.path.join(HERE, "..", "..", "..", "..", "code", "results")) if os.path.isdir(d))
SUMMARY_PATH = os.path.join(R, "r29_summary.json")

NICE = {
    "mobilenetv3_small": "MobileNetV3-Small",
    "efficientnet_lite0": "EfficientNet-Lite0",
    "deit_tiny": "DeiT-Tiny",
    "yolov8n": "YOLOv8n",
    "yolo11n": "YOLO11n",
    "yolo11n_seg": "YOLO11n-seg",
    "yolov8s": "YOLOv8s",
    "yolo11s": "YOLO11s",
}
ADMITTED7 = ("mobilenetv3_small", "efficientnet_lite0", "deit_tiny", "yolov8n", "yolo11n", "yolov8s", "yolo11s")


def f(x, d=2):
    return "--" if x is None else f"{x:.{d}f}"


def pmath(p):
    if p is None:
        return "\\text{--}"
    if p >= 0.001:
        return f"{p:.4f}" if p < 0.01 else (f"{p:.4f}" if p < 0.05 else f"{p:.2f}")
    m, e = f"{p:.1e}".split("e")
    return f"{m}{{\\times}}10^{{{int(e)}}}"


def build():
    S = json.load(open(SUMMARY_PATH, encoding="utf-8"))
    T = {}


    nb_rows = []
    for k in ("lat_t1", "lat_t2", "lat_t3", "lat_t4"):
        v = S["calib"]["neigh"][k]
        eng, hz = v["spec"].split(":")
        nb_rows.append(
            f"\\textsf{{{k.replace('_', '\\_')}}} & {NICE.get(eng.replace('_fp16', ''), eng)} & {hz} & "
            f"{f(v['period_ms'], 2)} & {f(v['gpu_mhz'], 0)} & {f(v['p50'], 2)} & {f(v['p99'], 2)} & "
            f"{f(100 * v['dmiss_period'], 2)}\\\\"
        )
    T["calib"] = (
        "\\begin{table}[!t]\n"
        "\\caption{Step~0 calibration for Plan~R29 under stock \\texttt{nvhost\\_podgov} (\\texttt{r29\\_calib.json}): "
        "four tight natural-period neighbours alone (15~s after 6~s warm-up). Natural frame-period misses ($D=P$) are "
        "0.00\\% on three neighbours and 0.37\\% on \\textsf{lat\\_t3}, removing idle DVFS clock lag from the deadline metric.}\n"
        "\\label{tab:r29calib}\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{2.5pt}\n"
        "\\begin{tabular}{@{}llrrrrrr@{}}\n\\toprule\n"
        "Label & Engine (FP16) & Hz & $P$ (ms) & MHz & p50 & p99 & $D{=}P$ (\\%)\\\\\n\\midrule\n"
        + "\n".join(nb_rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )


    co = S["coloc_feasible_timeline"]
    ar = co["arms"]
    phr = co["primary_holm_runs"]
    phm = co["coprimary_holm_models"]
    crows = []
    for key, lab in (
        ("fixed-no-yield", "Fixed design, no yield (\\textsf{fixed-no-yield})"),
        ("comity-nowait", "Matched no-wait control (\\textsf{comity-nowait})"),
        ("comity-full", "Frozen final Comity (\\textsf{comity-full})"),
    ):
        a = ar[key]
        crows.append(
            f"{lab} & {a['n']} & {f(a['dmiss_period_pct'], 2)} & {f(a['r99_podgov'], 3)} & "
            f"{f(a['miss_pct'], 2)} & {a['runs_le_2pct']}/{a['n']} & {f(a['gpu_mhz'], 1)} & {f(a['be_gpu_thr'], 3)}\\\\"
        )
    T["coloc"] = (
        "\\begin{table*}[!t]\n"
        "\\caption{Part~R29-1 co-located-feasible stock-DVFS evaluation across all seven check-admitted models "
        "(seeds 61--63, 21 paired runs, \\texttt{r29\\_coloc\\_stats.jsonl}). Neighbour metric: clock-independent "
        "natural frame-period misses ($D=P$, 0.00--0.37\\% alone) and p99 relative to alone under stock DVFS "
        "(p99$_{\\mathrm{podgov}}$). Holm-adjusted primary tests at run level ($n=21$) and co-primary model-cluster "
        f"level ($n=7$): H1a ($D{{=}}P$ vs fixed, 21/21 runs, 7/7 models) $p_{{\\mathrm{{H}}}}={pmath(phr['H1a_dP_vs_fix']['p_holm'])}$ "
        f"and ${pmath(phm['H1a_dP_vs_fix']['p_holm'])}$; H1b ($D{{=}}P$ vs matched no-wait, 19/21 runs, 6/7 models) "
        f"$p_{{\\mathrm{{H}}}}={pmath(phr['H1b_dP_vs_nowait']['p_holm'])}$ and ${pmath(phm['H1b_dP_vs_nowait']['p_holm'])}$; "
        f"H2a (wait miss cost vs no-wait $<1$~pp: $+0.13$~pp) $p_{{\\mathrm{{H}}}}={pmath(phr['H2a_miss_vs_nowait_1pt']['p_holm'])}$ "
        f"(run 95\\% UCB $+0.51$~pp) and ${pmath(phm['H2a_miss_vs_nowait_1pt']['p_holm'])}$ (7-model UCB $+0.56$~pp); "
        f"H2b (miss cost vs fixed $<1$~pp: $+3.04$~pp from \\cfg{{gpud}}$\\to$\\cfg{{gpur}} on YOLOv8s/YOLO11s) "
        f"not confirmed ($p_{{\\mathrm{{H}}}}={pmath(phr['H2b_miss_vs_fix_1pt']['p_holm'])}$ and ${pmath(phm['H2b_miss_vs_fix_1pt']['p_holm'])}$).}}\n"
        "\\label{tab:r29coloc}\n\\centering\n\\footnotesize\n"
        "\\begin{tabular}{@{}lrrrrrrr@{}}\n\\toprule\n"
        "Arm (7 admitted models $\\times$ 3 seeds) & Runs & $D{=}P$ (\\%) & p99$_{\\mathrm{podgov}}$ & Own (\\%) & $\\leq$2\\% & MHz & BE GPU\\\\\n\\midrule\n"
        + "\n".join(crows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
    )

    T["coloc"] = T["coloc"].replace("; ", ", ")


    pm = co["per_model"]
    raw_rows = [json.loads(l) for l in open(os.path.join(R, "r29_coloc_stats.jsonl"), encoding="utf-8")]
    mrows = []
    for m in ADMITTED7:
        def exact_arm(rt):
            sub = [r for r in raw_rows if r["model"] == m and r["rt"] == rt]
            return (100.0 * sum(r["dmiss_period_mean"] for r in sub) / len(sub),
                    100.0 * sum(r["miss"] for r in sub) / len(sub))
        d0, o0 = exact_arm("fixed-no-yield")
        dn, on = exact_arm("comity-nowait")
        d1, o1 = exact_arm("comity-full")
        v0 = pm[m]["fixed-no-yield"]
        vn = pm[m]["comity-nowait"]
        v1 = pm[m]["comity-full"]
        lo = S["calib"]["lam_op"][m]
        mrows.append(
            f"{NICE[m]} & {lo['lam_op']:.0f} ({lo['frac']:.2f}$\\times$) & "
            f"{f(d0, 2)} / {f(o0, 2)} & "
            f"{f(dn, 2)} / {f(on, 2)} & "
            f"{f(d1, 2)} / {f(o1, 2)} & "
            f"{v0['runs_le_2pct']}/{vn['runs_le_2pct']}/{v1['runs_le_2pct']} & "
            f"{f(vn['gpu_mhz'], 0)}/{f(v1['gpu_mhz'], 0)}\\\\"
        )
    T["model"] = (
        "\\begin{table*}[!t]\n"
        "\\caption{Part~R29-1 per-model means over three seeds (61--63): natural-period misses $D{=}P$ (\\%) / own SLO "
        "misses (\\%), runs within the 2\\% budget (fixed / no-wait / Comity, out of 3), and mean GPU clocks "
        "(no-wait / Comity, MHz). Across the five lighter models (top five rows), Comity cuts $D{=}P$ from 5.57\\% "
        "(fixed) and 6.08\\% (no-wait) to 2.89\\% while keeping 13/15 runs within 2\\% (fixed 15/15, no-wait 14/15). "
        "On YOLOv8s and YOLO11s, switching from \\cfg{gpud} to \\cfg{gpur} without waiting (no-wait) already raises "
        "misses from 0.32--0.81\\% to 7.90--12.42\\% (0/6 within 2\\%), while waits themselves add $+0.14$ and $-1.08$~pp.}\n"
        "\\label{tab:r29model}\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3.2pt}\n"
        "\\begin{tabular}{@{}llccccc@{}}\n\\toprule\n"
        "Model & $\\lambda_{\\mathrm{op}}$ & Fixed ($D{=}P$/Own) & No-wait ($D{=}P$/Own) & Comity ($D{=}P$/Own) & $\\leq$2\\% & MHz (nw/full)\\\\\n\\midrule\n"
        + "\n".join(mrows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
    )


    dm = S["dram_matched_control"]
    drows = []
    for r in dm["per_model"]:
        sg = "$+$" if r["gpur_over_gpud_pct"] >= 0 else "$-$"
        drows.append(
            f"{NICE[r['model']]} & {f(r['gpur_thr'], 1)} / {f(r['gpud_thr'], 1)} & "
            f"{f(r['gpur_miss'], 2)} / {f(r['gpud_miss'], 2)} & "
            f"{f(r['gpur_gbps'], 2)} / {f(r['gpud_gbps'], 2)} & "
            f"{sg}{f(abs(r['gpur_over_gpud_pct']), 2)}\\% & "
            f"{f(r['gpur_soc_w'], 2)} / {f(r['gpud_soc_w'], 2)}\\\\"
        )
    drows.append("\\midrule")
    drows.append(
        f"Pooled (6 models, two-sided) & 0.25$\\lambda_{{\\mathrm{{op}}}}$ & $\\leq$1.6\\% / 0.0\\% & \\cfg{{gpur}} higher {dm['gpur_higher_bw']} & "
        f"$+${f(dm['mean_gpur_over_gpud_pct'], 2)}\\% & $p={pmath(dm['wilcoxon_two_sided_p'])}$\\\\"
    )
    T["dram"] = (
        "\\begin{table*}[!t]\n"
        "\\caption{Part~R29-2 low-load pure CPU DRAM-hog control (\\texttt{dram\\_r29.py}, 0.25$\\times\\lambda_{\\mathrm{op}}$, "
        "4 randomized blocks of 4.5~s next to 43.52~GB/s \\texttt{memhog}, 0\\% GPU, consistent \\cfg{gpur}-over-\\cfg{gpud} sign). "
        "Delivered throughput (req/s, unpaired Poisson draws), own SLO misses (\\%, 0.00--1.61\\%), retained \\texttt{memhog} "
        "DRAM bandwidth (GB/s), and \\texttt{VDD\\_SOC} rail power (W) show no detectable CPU-side DRAM penalty at low load "
        "($+0.32\\%$, two-sided $p=0.16$, \\texttt{VDD\\_SOC} within 0.02~W).}\n"
        "\\label{tab:r29dram}\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n"
        "Model & Thr (\\cfg{gpur}/\\cfg{gpud}) & Miss (\\%) & DRAM BW (GB/s) & \\cfg{gpur} over \\cfg{gpud} & \\texttt{VDD\\_SOC} (W)\\\\\n\\midrule\n"
        + "\n".join(drows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
    )

    with open(os.path.join(HERE, "r29_tables.tex"), "w", encoding="utf-8") as out:
        for k, v in T.items():
            out.write(f"%%R29:{k}%%\n{v}")
    print("wrote r29_tables:", list(T))


if __name__ == "__main__":
    if os.path.exists(SUMMARY_PATH):
        build()
    else:
        print("waiting for", SUMMARY_PATH)
