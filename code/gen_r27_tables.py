import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
R = next(d for d in (os.path.join(HERE, "results"), os.path.join(HERE, "..", "code", "results"),
                     os.path.join(HERE, "..", "..", "..", "..", "code", "results")) if os.path.isdir(d))
SUMMARY_PATH = os.path.join(R, "r27_summary.json")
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
        return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"
    m, e = f"{p:.1e}".split("e")
    return f"{m}{{\\times}}10^{{{int(e)}}}"


def build():
    S = json.load(open(SUMMARY_PATH))
    T = {}


    nb = S["calib"]["neigh"]
    nb_rows = []
    for k in ("lat_d1", "lat_d2", "lat_h1", "lat_h4"):
        v = nb[k]
        eng, hz = v["spec"].split(":")
        ratio = v["podgov_alone_p99"] / v["alone_p99"]
        nb_rows.append(
            f"\\textsf{{{k.replace('_', '\\_')}}} & {NICE.get(eng.replace('_fp16', ''), eng)} & {hz} & "
            f"{f(v['alone_p99'], 2)} & {f(v['d15_ms'], 2)} & {f(v['podgov_gpu_mhz'], 0)} & "
            f"{f(v['podgov_alone_p99'], 2)} ({f(ratio, 2)}$\\times$)\\\\"
        )
    T["calib"] = (
        "\\begin{table}[!t]\n"
        "\\caption{Periodic neighbours under locked 1020~MHz clocks (\\texttt{r24\\_neigh.json}) versus running alone "
        "under Jetson Linux R39.2.2's stock dynamic GPU governor (\\texttt{nvhost\\_podgov}, \\texttt{r27\\_calib.json}). "
        "Deadlines remain fixed at $1.5\\times$ the 1020~MHz p99 alone.}\n"
        "\\label{tab:r27calib}\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{2.8pt}\n"
        "\\begin{tabular}{@{}llrrrrr@{}}\n\\toprule\n"
        "Label & Engine (FP16) & Hz & p99$_{1020}$ & $1.5\\times$ & MHz$_{\\mathrm{alone}}$ & p99$_{\\mathrm{podgov}}$\\\\\n\\midrule\n"
        + "\n".join(nb_rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )


    tl = S["timeline"]
    a7 = tl["admitted7"]
    nl = tl["noloop_comparison"]
    pol = tl["policies_all9"]
    ph = tl["primary_holm"]
    pm = tl["per_model"]
    nl_r99 = sum(pm[m]["noloop"]["r99"] for m in ADMITTED7) / len(ADMITTED7)
    ca = tl["coupling_ablation"]

    rows = [
        f"Fixed design, no yield (7 admitted) & {tl['n_runs_admitted7']} & {f(a7['no_yield']['dmiss15_pct'], 1)} & "
        f"{f(a7['no_yield']['r99'], 2)} & {f(a7['no_yield']['miss_pct'], 2)} & {a7['no_yield']['runs_le_2pct']} & 0.00\\\\",
        f"Unlooped handoff (\\textsf{{noloop}}, 7 admitted) & {nl['n_runs']} & {f(nl['noloop_dmiss15_pct'], 1)} & "
        f"{f(nl_r99, 2)} & {f(nl['noloop_miss_pct'], 2)} & {nl['noloop_runs_le_2pct']} & {f(nl['noloop_fallbacks_mean'], 2)}\\\\",
        f"Unified Comity (\\textsf{{comity-full}}, 7 admitted) & {tl['n_runs_admitted7']} & {f(a7['comity_full']['dmiss15_pct'], 1)} & "
        f"{f(a7['comity_full']['r99'], 2)} & {f(a7['comity_full']['miss_pct'], 2)} & {a7['comity_full']['runs_le_2pct']} & {f(nl['comity_full_fallbacks_mean'], 2)}\\\\",
        "\\midrule",
        f"Fixed design, no yield (all 9 models) & {tl['n_runs_all9']} & {f(pol['no_yield']['dmiss15_pct'], 1)} & "
        f"{f(pol['no_yield']['r99'], 2)} & {f(pol['no_yield']['miss_pct'], 2)} & {pol['no_yield']['runs_le_2pct']} & 0.00\\\\",
        f"p99 check + unified Comity (all 9) & {tl['n_runs_all9']} & {f(pol['check_plus_full']['dmiss15_pct'], 1)} & "
        f"{f(pol['check_plus_full']['r99'], 2)} & {f(pol['check_plus_full']['miss_pct'], 2)} & {pol['check_plus_full']['runs_le_2pct']} & --\\\\",
        f"All 9 models, median $G$ & {tl['n_runs_all9']} & {f(pol['all_full_G50']['dmiss15_pct'], 1)} & "
        f"{f(pol['all_full_G50']['r99'], 2)} & {f(pol['all_full_G50']['miss_pct'], 2)} & {pol['all_full_G50']['runs_le_2pct']} & --\\\\",
        f"All 9 models, $G_{{\\mathrm{{p90}}}}$ on seg. & {tl['n_runs_all9']} & {f(pol['all_full_segGp90']['dmiss15_pct'], 1)} & "
        f"{f(pol['all_full_segGp90']['r99'], 2)} & {f(pol['all_full_segGp90']['miss_pct'], 2)} & {pol['all_full_segGp90']['runs_le_2pct']} & --\\\\",
        "\\midrule",
        f"MobileNetV3-S: \\textsf{{naive-stack}} (uncoord.) & 3 & {f(ca['mobilenetv3_small']['naive-stack']['dmiss15_pct'], 1)} & "
        f"{f(pm['mobilenetv3_small']['naive-stack']['r99'], 2)} & {f(ca['mobilenetv3_small']['naive-stack']['miss_pct'], 2)} & 0 & {f(ca['mobilenetv3_small']['naive-stack']['fallbacks_mean'], 2)}\\\\",
        f"MobileNetV3-S: \\textsf{{comity-full}} (unified) & 3 & {f(ca['mobilenetv3_small']['comity-full']['dmiss15_pct'], 1)} & "
        f"{f(pm['mobilenetv3_small']['comity-full']['r99'], 2)} & {f(ca['mobilenetv3_small']['comity-full']['miss_pct'], 2)} & 0 & {f(ca['mobilenetv3_small']['comity-full']['fallbacks_mean'], 2)}\\\\",
        f"YOLO11n: \\textsf{{naive-stack}} (uncoord.) & 3 & {f(ca['yolo11n']['naive-stack']['dmiss15_pct'], 1)} & "
        f"{f(pm['yolo11n']['naive-stack']['r99'], 2)} & {f(ca['yolo11n']['naive-stack']['miss_pct'], 2)} & 0 & {f(ca['yolo11n']['naive-stack']['fallbacks_mean'], 2)}\\\\",
        f"YOLO11n: \\textsf{{comity-full}} (unified) & 3 & {f(ca['yolo11n']['comity-full']['dmiss15_pct'], 1)} & "
        f"{f(pm['yolo11n']['comity-full']['r99'], 2)} & {f(ca['yolo11n']['comity-full']['miss_pct'], 2)} & 0 & {f(ca['yolo11n']['comity-full']['fallbacks_mean'], 2)}\\\\",
    ]
    T["tl"] = (
        "\\begin{table*}[!t]\n"
        "\\caption{Unified Comity on the changing deadline timeline under Jetson Linux R39.2.2's stock dynamic GPU "
        "governor (\\texttt{nvhost\\_podgov}, seeds 46--48, \\texttt{analyze\\_r27.py}). Late: periodic-neighbour jobs "
        "past 1.5 times max-clock p99 alone (\\%). p99: relative to max-clock alone. Own: service SLO misses (\\%). "
        "$\\leq$2\\%: runs within the 2\\% budget. Fallb.: mean 10-s fallbacks per run. Primary Holm-adjusted run-level "
        f"tests: H1 $p_{{\\mathrm{{H}}}}={pmath(ph['H1_dmiss15_admitted7']['p_holm'])}$, "
        f"H2 (1-pt non-inf.) $p_{{\\mathrm{{H}}}}={pmath(ph['H2_own_miss_noninf_1pt']['p_holm'])}$, "
        f"H3 $p_{{\\mathrm{{H}}}}={pmath(ph['H3_policy_check_all9']['p_holm'])}$ (drops 6 structural zeros of the 2 refused models, Pratt $p=2.1{{\\times}}10^{{-5}}$).}}\n"
        "\\label{tab:r27tl}\n\\centering\n\\footnotesize\n"
        "\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\n"
        "Policy / arm & Runs & Late (\\%) & p99 / alone & Own (\\%) & $\\leq$2\\% & Fallb.\\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
    )

    T["tl"] = T["tl"].replace("$.}\n\\label", "$.}\n\\label")


    mrows = []
    for m in ADMITTED7 + SEG2:
        v0 = pm[m]["fixed-no-yield"]
        v1 = pm[m]["comity-full"]
        vg = pm[m].get("comity-Gp90")
        alt = f"{f(vg['dmiss15_pct'], 1)} / {f(vg['r99'], 2)} / {f(vg['miss_pct'], 2)}" if vg else (
            f"{f(pm[m]['noloop']['dmiss15_pct'], 1)} / {f(pm[m]['noloop']['r99'], 2)} / {f(pm[m]['noloop']['miss_pct'], 2)}"
            if "noloop" in pm[m] else "--"
        )
        mrows.append(
            f"{NICE[m]} & \\cfg{{{S['calib']['fixed_design'][m]}}} & "
            f"{f(v0['dmiss15_pct'], 1)} / {f(v0['r99'], 2)} / {f(v0['miss_pct'], 2)} & "
            f"{f(v1['dmiss15_pct'], 1)} / {f(v1['r99'], 2)} / {f(v1['miss_pct'], 2)} & "
            f"{alt} & {f(v1['gpu_mhz'], 0)} & {f(v1['power_w'], 1)}\\\\"
        )
    T["model"] = (
        "\\begin{table*}[!t]\n"
        "\\caption{Unified timeline per service model (means over three seeds): periodic-neighbour late jobs (\\%) / "
        "neighbour p99 relative to alone / own SLO misses (\\%). Comparator column: \\textsf{noloop} for the seven "
        "admitted models, \\textsf{comity-Gp90} ($G_{\\mathrm{p90}}$) for the two segmentation models. GPU MHz and "
        "board power under \\textsf{comity-full}.}\n"
        "\\label{tab:r27model}\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\begin{tabular}{@{}llcccrr@{}}\n\\toprule\n"
        "Model & Fixed cfg. & No yield & Unified Comity & \\textsf{noloop} or $G_{\\mathrm{p90}}$ & MHz & W\\\\\n\\midrule\n"
        + "\n".join(mrows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
    )


    alg = S["alg_cells"]
    seg = S["seg_cells"]
    drf = S["drift_cells"]
    crows = [
        "\\multicolumn{6}{@{}l}{\\emph{Gate completion algebra} (16 cells: MobileNetV3-S, YOLO11n)}\\\\",
    ]
    for k, lab in (("typed", "No yielding (\\emph{typed})"),
                   ("yield2-old", "Gate, old $c=t+w+H+G$"),
                   ("yield2-fix", "Gate, exact $c=\\max(t+w+H,v)+G$"),
                   ("yield10", "Exact $c$ + budget loop")):
        v = alg["arms"][k]
        crows.append(f"{lab} & {v['n_cells']} & {f(v['dmiss15_pct'], 1)} & {f(v['r99'], 2)} & {f(v['miss_pct'], 2)} & {f(v['forced_pct'], 1)}\\\\")
    crows.append("\\midrule\\multicolumn{6}{@{}l}{\\emph{Segmentation span quantile} (16 cells: YOLO11n-seg, YOLOv8n-seg)}\\\\")
    for k, lab in (("typed", "No yielding (\\emph{typed})"),
                   ("yield10-G50", "Loop, median span $G_{0.50}$"),
                   ("yield10-Gp90", "Loop, 90th-pct.\\ span $G_{0.90}$")):
        v = seg["arms"][k]
        crows.append(f"{lab} & {v['n_cells']} & {f(v['dmiss15_pct'], 1)} & {f(v['r99'], 2)} & {f(v['miss_pct'], 2)} & {f(v['forced_pct'], 1)}\\\\")

    drift_exact_miss = {}
    drift_jsonl = os.path.join(R, "r27_drift_cells.jsonl")
    if os.path.exists(drift_jsonl):
        from collections import defaultdict
        by_c = defaultdict(list)
        for line in open(drift_jsonl):
            r = json.loads(line)
            by_c[(r["model"], r["cotenant"], r["load"], r["arm"])].append(r["miss"] * 100.0)
        for arm in ("typed", "static-grid", "pll-grid"):
            cs = [sum(v) / len(v) for k, v in by_c.items() if k[3] == arm]
            drift_exact_miss[arm] = sum(cs) / len(cs)
    crows.append("\\midrule\\multicolumn{6}{@{}l}{\\emph{Camera clock drift, $+600$~ppm, 12~s} (12 cells, 3 models)}\\\\")
    for k, lab in (("typed", "No yielding (\\emph{typed})"),
                   ("static-grid", "Loop, static initial $t_0$"),
                   ("pll-grid", "Loop, BusyFlag phase tracking")):
        v = drf["arms"][k]
        m_val = drift_exact_miss.get(k, v["miss_pct"])
        crows.append(f"{lab} & {v['n_cells']} & {f(v['dmiss15_pct'], 1)} & {f(v['r99'], 2)} & {f(m_val, 2)} & {f(v['forced_pct'], 1)}\\\\")

    T["cells"] = (
        "\\begin{table}[!t]\n"
        "\\caption{Controlled cell evaluations under stock \\texttt{nvhost\\_podgov} (\\texttt{cells\\_r27.py}, "
        "\\texttt{analyze\\_r27.py}): periodic-neighbour late jobs past 1.5 times alone p99 (\\%), neighbour p99 "
        "relative to alone, service SLO misses (\\%), and forced gate submissions (\\%).}\n"
        "\\label{tab:r27cells}\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{2.6pt}\n"
        "\\begin{tabular}{@{}lrrrrr@{}}\n\\toprule\n"
        "Arm & Cells & Late & p99 & Own & Forced\\\\\n\\midrule\n"
        + "\n".join(crows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )

    with open(os.path.join(HERE, "r27_tables.tex"), "w", encoding="utf-8") as out:
        for k, v in T.items():
            out.write(f"%%R27:{k}%%\n{v}")
    print("wrote r27_tables:", list(T))


if __name__ == "__main__":
    if os.path.exists(SUMMARY_PATH):
        build()
    else:
        print("waiting for", SUMMARY_PATH)
