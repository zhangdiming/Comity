import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
R = next(d for d in (os.path.join(HERE, "results"), os.path.join(HERE, "..", "code", "results"),
                     os.path.join(HERE, "..", "..", "..", "..", "code", "results")) if os.path.isdir(d))
SUMMARY_PATH = os.path.join(R, "r30_summary.json")
CALIB_PATH = os.path.join(R, "r30_calib.json")
RAW_PATH = os.path.join(R, "r30_admit_stats.jsonl")

NICE = {
    "mobilenetv3_small": "MobileNetV3-Small",
    "efficientnet_lite0": "EfficientNet-Lite0",
    "deit_tiny": "DeiT-Tiny",
    "yolov8n": "YOLOv8n",
    "yolo11n": "YOLO11n",
    "yolo11n_seg": "YOLO11n-seg",
    "yolov8n_seg": "YOLOv8n-seg",
    "yolov8s": "YOLOv8s",
    "yolo11s": "YOLO11s",
}
ALL9 = (
    "mobilenetv3_small", "efficientnet_lite0", "deit_tiny",
    "yolov8n", "yolo11n", "yolov8n_seg", "yolo11n_seg",
    "yolov8s", "yolo11s",
)


def f(x, d=2):
    return "--" if x is None else f"{x:.{d}f}"


def pmath(p):
    if p is None:
        return "\\text{--}"
    if p >= 0.001:
        return f"{p:.4f}" if p < 0.05 else f"{p:.2f}"
    m, e = f"{p:.1e}".split("e")
    return f"{m}{{\\times}}10^{{{int(e)}}}"


def build():
    S = json.load(open(SUMMARY_PATH, encoding="utf-8"))
    C = json.load(open(CALIB_PATH, encoding="utf-8"))
    RAW = [json.loads(l) for l in open(RAW_PATH, encoding="utf-8")]
    T = {}


    arows = []
    for m in ALL9:
        a = C["admission"][m]
        sw = a["sweep"]

        last = next((x for x in sw if abs(x["rate"] - a["lam_op"]) < 1e-6), sw[-1])
        flr = sw[-1]
        dec = "admit" if a["admit_yielding"] else "refuse"
        if m == "mobilenetv3_small":
            dec += r"$^{\dagger}$"
        mf = 100.0 * last["miss_fix"]
        my = None if last["miss_yld"] is None else 100.0 * last["miss_yld"]
        if not a["admit_yielding"]:

            my_str = f"{f(my, 2)} ({f(100.0 * flr['miss_yld'], 2)} at 0.20$\\times$)" if my is not None else "--"
        else:
            my_str = f"{f(my, 2)}"
        arows.append(
            f"{NICE[m]} & {a['lam_op']:.1f} ({a['frac']:.2f}$\\times$) & \\cfg{{{a['fixed_cfg']}}} & "
            f"\\cfg{{{last['yld_cfg']}}} & {f(mf, 2)} & {my_str} & {dec}\\\\"
        )
    T["calib"] = (
        "\\begin{table*}[!t]\n"
        r'\caption{R30 calibration beside YOLO11s at 60~Hz. Fractions use the 1020-MHz saturation rate. The two miss columns refer to the selected rate without waiting. The dagger marks the rate at which fixed and yielding paths shared a measurement but a distinct lower-rate configuration went untested until the post-run verification. The last two models retained their fixed paths.}' + "\n"
        "\\label{tab:r30calib}\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\begin{tabular}{@{}lcllrrl@{}}\n\\toprule\n"
        "Model & $\\lambda_{\\mathrm{op}}$ (frac) & Fixed cfg & Yield cfg & Fix (\\%) & \\cfg{gpur} (\\%) & Decision\\\\\n\\midrule\n"
        + "\n".join(arows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
    )


    def exact_group(sub):
        n = len(sub)
        dp = 100.0 * sum(r["dmiss_period_mean"] for r in sub) / n
        r99 = sum(r["r99_podgov_mean"] for r in sub) / n
        own = 100.0 * sum(r["miss"] for r in sub) / n
        le2 = sum(1 for r in sub if r["miss"] <= 0.02 + 1e-12)
        mhz = sum(r["gpu_mhz_mean"] for r in sub) / n
        be = sum(r["be_gpu_thr"] for r in sub) / n
        return n, dp, r99, own, le2, mhz, be

    adm_set = set(S["admitted_models"])
    ref_set = set(S["refused_models"])
    adm_rows = [r for r in RAW if r["model"] in adm_set]
    ref_rows = [r for r in RAW if r["model"] in ref_set]

    crows = ["\\multicolumn{8}{@{}l}{\\emph{Prospectively admitted models (7 models $\\times$ 3 seeds = 21 runs per arm)}}\\\\"]
    for rt, lab in (
        ("fixed-no-yield", "Fixed design, no yield (\\textsf{fixed-no-yield})"),
        ("comity-nowait", "Matched no-wait control (\\textsf{comity-nowait})"),
        ("comity-reactive", "Reactive policy (\\textsf{comity-reactive})"),
        ("comity-full", "Frozen final Comity (\\textsf{comity-full})"),
        ("mps-low", "Same-user MPS low priority (\\textsf{mps-low})"),
    ):
        n, dp, r99, own, le2, mhz, be = exact_group([r for r in adm_rows if r["rt"] == rt])
        crows.append(f"{lab} & {n} & {f(dp, 2)} & {f(r99, 3)} & {f(own, 2)} & {le2}/{n} & {f(mhz, 1)} & {f(be, 3)}\\\\")

    crows.append("\\midrule")
    crows.append("\\multicolumn{8}{@{}l}{\\emph{All nine models end-to-end (9 models $\\times$ 3 seeds = 27 runs per arm)}}\\\\")
    all_fix = [r for r in RAW if r["rt"] == "fixed-no-yield"]
    all_pol = [r for r in adm_rows if r["rt"] == "comity-full"] + [r for r in ref_rows if r["rt"] == "fixed-no-yield"]
    all_uns = [r for r in RAW if r["rt"] == "comity-full"]
    all_mps = [r for r in RAW if r["rt"] == "mps-low"]
    for lab, sub in (
        ("Fixed design, no yield (\\textsf{fixed-no-yield})", all_fix),
        ("Screened policy (\\textsf{comity-policy})", all_pol),
        ("Unscreened Comity (all 9 yielding)", all_uns),
        ("Same-user MPS low priority (\\textsf{mps-low})", all_mps),
    ):
        n, dp, r99, own, le2, mhz, be = exact_group(sub)
        crows.append(f"{lab} & {n} & {f(dp, 2)} & {f(r99, 3)} & {f(own, 2)} & {le2}/{n} & {f(mhz, 1)} & {f(be, 3)}\\\\")

    T["arms"] = (
        "\\begin{table*}[!t]\n"
        r'\caption{R30 stock DVFS with one Linux user and natural frame deadlines. The first panel contains five measured arms on the seven selected models. The screened policy in the second panel reuses six fixed runs for the other two models. The nine-model rows therefore overlap. BE GPU is throughput relative to the best-effort neighbour alone.}' + "\n"
        "\\label{tab:r30arms}\n\\centering\n\\footnotesize\n"
        "\\begin{tabular}{@{}lrrrrrrr@{}}\n\\toprule\n"
        "Arm & Runs & $D{=}P$ (\\%) & p99$_{\\mathrm{podgov}}$ & Own (\\%) & $\\leq$2\\% & MHz & BE GPU\\\\\n\\midrule\n"
        + "\n".join(crows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
    )


    mrows = []
    for m in ALL9:
        adm = m in adm_set
        def ex(rt):
            sub = [r for r in RAW if r["model"] == m and r["rt"] == rt]
            if not sub:
                return None, None, None
            return (100.0 * sum(r["dmiss_period_mean"] for r in sub) / len(sub),
                    100.0 * sum(r["miss"] for r in sub) / len(sub),
                    sum(1 for r in sub if r["miss"] <= 0.02 + 1e-12))
        d0, o0, k0 = ex("fixed-no-yield")
        dn, on, kn = ex("comity-nowait")
        dr, or_, kr = ex("comity-reactive")
        dc, oc, kc = ex("comity-full")
        dm, om, km = ex("mps-low")
        lo = C["admission"][m]
        tag = "" if adm else "$^{*}$"
        nw_s = f"{f(dn, 2)} / {f(on, 2)}" if dn is not None else "--"
        re_s = f"{f(dr, 2)} / {f(or_, 2)}" if dr is not None else "--"
        k_s = f"{k0}/{kr}/{kc}/{km}" if kr is not None else f"{k0}/--/{kc}/{km}"
        if m == "yolov8s":
            mrows.append("\\midrule")
        mrows.append(
            f"{NICE[m]}{tag} & {lo['lam_op']:.1f} & {f(d0, 2)} / {f(o0, 2)} & {nw_s} & {re_s} & "
            f"{f(dc, 2)} / {f(oc, 2)} & {f(dm, 2)} / {f(om, 2)} & {k_s}\\\\"
        )
    T["model"] = (
        "\\begin{table*}[!t]\n"
        r'\caption{Means over seeds 71--73. Each pair reports neighbour frame misses and own SLO misses (\%). The last column counts runs meeting the 2\% target for fixed, reactive, full and MPS, respectively. Asterisks identify rejected models. The full runs for those models are negative controls. Dashes indicate arms that were never run.}' + "\n"
        "\\label{tab:r30model}\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{2.6pt}\n"
        "\\begin{tabular}{@{}lrcccccc@{}}\n\\toprule\n"
        "Model & $\\lambda_{\\mathrm{op}}$ & Fixed & No-wait & Reactive & Comity & MPS-low & $\\leq$2\\%\\\\\n\\midrule\n"
        + "\n".join(mrows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
    )


    nrows = []
    for nb in ("lat_t1", "lat_t2", "lat_t3", "lat_t4"):
        nc = C["neigh"][nb]["podgov_alone"]
        spec = C["neigh"][nb]["spec"]
        P = nc["period_ms"]; J = nc["j_active_ms"]; gap = P - J - 1.0
        pn = S["per_neighbour_admitted"][nb]
        label, engine = (value.replace("_", r"\_") for value in (nb, spec))
        nrows.append(
            f"\\textsf{{{label}}} ({engine}) & {f(P, 2)} & {f(J, 2)} & {f(gap, 2)} & "
            f"{f(pn['fixed-no-yield']['dP_pct'], 2)} & {f(pn['comity-nowait']['dP_pct'], 2)} & "
            f"{f(pn['comity-reactive']['dP_pct'], 2)} & {f(pn['comity-full']['dP_pct'], 2)} & "
            f"{f(pn['mps-low']['dP_pct'], 2)}\\\\"
        )
    T["neigh"] = (
        "\\begin{table*}[!t]\n"
        r'\caption{Neighbour misses (\%) on the seven selected models. Period $P$, duration proxy $\widehat J$ and nominal gap $L=P-\widehat J-2\gamma$ are in ms, with $\gamma=0.5$~ms. The proxy uses isolated median response time scaled by mean GPU frequency relative to 1020~MHz. The gate updates its own duration estimates online.}' + "\n"
        "\\label{tab:r30neigh}\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3.0pt}\n"
        "\\begin{tabular}{@{}lrrrrrrrr@{}}\n\\toprule\n"
        "Neighbour (spec) & $P$ & $\\widehat J$ & $L$ & Fixed & No-wait & Reactive & Comity & MPS-low\\\\\n\\midrule\n"
        + "\n".join(nrows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
    )

    with open(os.path.join(HERE, "r30_tables.tex"), "w", encoding="utf-8") as out:
        for k, v in T.items():
            out.write(f"%%R30:{k}%%\n{v}")
    print("wrote r30_tables:", list(T))


if __name__ == "__main__":
    if os.path.exists(SUMMARY_PATH):
        build()
    else:
        print("waiting for", SUMMARY_PATH)
