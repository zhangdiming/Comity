import json, math, os

HERE = os.path.dirname(os.path.abspath(__file__))
R = next(d for d in (os.path.join(HERE, "results"), os.path.join(HERE, "..", "code", "results"),
                     os.path.join(HERE, "..", "..", "..", "..", "code", "results")) if os.path.isdir(d))
S = json.load(open(os.path.join(R, "r24_summary.json")))
NICE = {"mobilenetv3_small": "MobileNetV3-Small", "efficientnet_lite0": "EfficientNet-Lite0", "deit_tiny": "DeiT-Tiny",
        "yolov8n": "YOLOv8n", "yolo11n": "YOLO11n", "yolo11n_seg": "YOLO11n-seg", "yolov8n_seg": "YOLOv8n-seg"}
ORDER = ["mobilenetv3_small", "efficientnet_lite0", "deit_tiny", "yolov8n", "yolo11n", "yolo11n_seg"]
NB = {"lat_d1": "YOLO11n 60~Hz", "lat_d2": "YOLOv8s 40~Hz", "lat_h1": "YOLO11n-seg 30~Hz", "lat_h4": "YOLO11s 60~Hz"}
ARMS = ["typed", "nowait", "yield2", "yield3", "mps-low"]
T = {}


def f(x, d=1): return f"{x:.{d}f}"


def pexp(p):
    if p is None: return "--"
    if p >= 0.001: return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"
    m, e = f"{p:.1e}".split("e"); return f"${m}{{\\times}}10^{{{int(e)}}}$"


C = json.load(open(os.path.join(R, "r24_neigh_calib.json")))["neigh"]
rows = []
for k in ("lat_d1", "lat_d2", "lat_h1", "lat_h4"):
    v = C[k]; a = v["alone"]; pr = v.get("probe10")
    rows.append(f"\\textsf{{{k.replace('_', chr(92) + '_')}}} & {NB[k]} & {'added' if pr else 'held out'} & "
                f"{f(pr['p50'], 2) if pr else '--'} & {f(a['p50'], 2)} & {f(a['p99'], 2)} & {f(v['d15_ms'], 2)} & {f(v['d20_ms'], 2)}\\\\")
T["neigh"] = ("\\begin{table}[!t]\n\\caption{Neighbours of the deadline test: job p50 at 10~Hz (rate rule, added neighbours only), "
              "job p50 and p99 alone over 30~s at the registered clocks, and the deadlines at 1.5 and 2 times the p99 alone "
              "(ms, \\texttt{results/r24\\_neigh\\_calib.json}).}\n\\label{tab:r24neigh}\n\\centering\n\\footnotesize\n"
              "\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}llcrrrrr@{}}\n\\toprule\n"
              "Label & Neighbour & & Probe & p50 & p99 & 1.5$\\times$ & 2$\\times$\\\\\n\\midrule\n" + "\n".join(rows) +
              "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


c1 = S["c1"]; h = c1["hypotheses"]; sec = c1["secondary"]; sens = json.load(open(os.path.join(R, "r24_sensitivity.json")))["hypotheses"]


def s(x, d=2):
    return f"${x:.{d}f}$".replace("$-", "$-") if x < 0 else f"{x:.{d}f}"


def two_sided(metric, a="yield3", b="mps-low"):

    d = [c[a][metric] - c[b][metric] for c in S["c1"]["cells"]]
    nz = [x for x in d if x != 0]
    try:
        from scipy.stats import wilcoxon
        return float(wilcoxon(nz).pvalue)
    except ImportError:
        n = len(nz); pairs = sorted((abs(x), i) for i, x in enumerate(nz))
        ranks, i = [0.0] * n, 0
        while i < n:
            j = i
            while j + 1 < n and pairs[j + 1][0] == pairs[i][0]: j += 1
            avg = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1): ranks[pairs[k][1]] = avg
            i = j + 1
        w = min(sum(r for r, x in zip(ranks, nz) if x > 0), sum(r for r, x in zip(ranks, nz) if x < 0))
        ties = {}
        for v, _ in pairs: ties[v] = ties.get(v, 0) + 1
        mu = n * (n + 1) / 4.0
        var = (n * (n + 1) * (2 * n + 1) - sum(t * (t * t - 1) for t in ties.values()) / 2.0) / 24.0
        return float(math.erfc(abs(w - mu) / math.sqrt(2.0 * var)))


def trow(name, v, holm=True, unit="points", p=None):
    return (f"{name} & {v['n']} & {s(v['mean_diff'])} & {s(v['median_diff'])} & {v['lower']}/{v['higher']} & "
            f"{pexp(v['p'] if p is None else p)} & {pexp(v.get('p_holm')) if holm else '--'} & {v['models_expected_sign']}/{len(v.get('per_model', range(6)))} & "
            f"{s(v['boot95'][0])}, {s(v['boot95'][1])}\\\\")


rows = [trow("H1a late, loop $-$ none", h["H1a"]), trow("H1b late, loop $-$ no waits", h["H1b"]),
        trow("H2 own misses, loop $-$ no waits", h["H2"]),
        "\\midrule",
        trow("Late at 2$\\times$, loop $-$ none", sec["dmiss2_vs_typed"], False),
        trow("Late at 2$\\times$, loop $-$ no waits", sec["dmiss2_vs_nowait"], False),
        trow("p99/alone, loop $-$ none", sec["r99_vs_typed"], False),
        trow("p99/alone, loop $-$ no waits", sec["r99_vs_nowait"], False),
        trow("Own misses, loop $-$ gate$^{a}$", sec["yield3_vs_yield2_miss_where_yield2_over"], False),
        trow("Late, loop $-$ gate", sec["yield3_vs_yield2_dmiss15"], False),
        trow("Late, loop $-$ MPS low$^{c}$", sec["yield3_vs_mps_dmiss15"], False, p=two_sided("dmiss15")),
        trow("Own misses, loop $-$ MPS low$^{c}$", sec["yield3_vs_mps_miss"], False, p=two_sided("miss")),
        "\\midrule",
        trow("Added: H1a", sec["new_neighbours"]["H1a"], False), trow("Added: H1b", sec["new_neighbours"]["H1b"], False),
        trow("Added: H2", sec["new_neighbours"]["H2"], False),
        "\\midrule",
        trow("Without one rep.$^{b}$: H1a", dict(sens["H1a"]), True), trow("Without one rep.$^{b}$: H1b", dict(sens["H1b"]), True),
        trow("Without one rep.$^{b}$: H2", dict(sens["H2"]), True)]
T["tests"] = ("\\begin{table*}[!t]\n\\caption{Deadline test: paired comparisons over cells (\\texttt{analyze\\_r24.py}, "
              "\\texttt{r24\\_sensitivity.py}). Late: share of the neighbour's jobs past 1.5 times its p99 alone (\\%). "
              "Differences in points (p99: in multiples of alone) for H2 before subtracting its one-point margin. $p$: "
              "one-sided Wilcoxon signed-rank (alternative: the first arm lower, for H2 the difference minus one point "
              "below zero), zero differences dropped. Models: models whose mean difference is negative (H2: below one "
              "point), of those with cells in the comparison. Interval: 95\\% bootstrap over models of the mean difference. Rows "
              "below the first block are secondary (descriptive with the same test). $^{a}$The 9 cells where the gate "
              "without the loop exceeded 2\\%. $^{b}$Amendment~1 of the plan: YOLO11n, \\textsf{lat\\_d1}, load 0.35, "
              "the first repetition without yielding left out. $^{c}$Two-sided, as the plan reads this comparison (\\texttt{gen\\_r24\\_tables.py} from the cells).}\n\\label{tab:r24tests}\n\\centering\n\\footnotesize\n"
              "\\begin{tabular}{@{}lrrrrrrrr@{}}\n\\toprule\nComparison & Cells & Mean & Median & Lower/higher & $p$ & "
              "$p_{\\mathrm{H}}$ & Models & Interval\\\\\n\\midrule\n" + "\n".join(rows) +
              "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


AN = {"typed": "none (\\emph{typed})", "nowait": "no waits (\\emph{nowait})", "yield2": "gate (\\emph{yield2})",
      "yield3": "loop (\\emph{yield3})", "mps-low": "MPS low (\\emph{mps-low})"}
rows = []
for a in ARMS:
    v, w = sec["arms"][a], sec["arms_new"][a]
    rows.append(f"{AN[a]} & {f(v['miss'], 2)} & {v['within_budget']} & {f(v['dmiss15'])} & {f(v['dmiss2'])} & {f(v['r99'], 2)} & "
                f"{f(w['miss'], 2)} & {f(w['dmiss15'])} & {f(w['r99'], 2)}\\\\")
T["arms"] = ("\\begin{table}[!t]\n\\caption{Deadline test per arm, means over the 48 cells and over the 24 cells of the two "
             "added neighbours: own misses (\\%), cells within the 2\\% budget, neighbour jobs late at 1.5 and 2 times "
             "alone p99 (\\%), and neighbour p99 relative to alone.}\n\\label{tab:r24arms}\n\\centering\n\\footnotesize\n"
             "\\setlength{\\tabcolsep}{2.4pt}\n\\begin{tabular}{@{}lrrrrrrrr@{}}\n\\toprule\n"
             "& \\multicolumn{5}{c}{48 cells} & \\multicolumn{3}{c}{24 added}\\\\\n\\cmidrule(lr){2-6}\\cmidrule(l){7-9}\n"
             "Arm & Own & ${\\leq}2\\%$ & 1.5$\\times$ & 2$\\times$ & p99 & Own & 1.5$\\times$ & p99\\\\\n\\midrule\n" +
             "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


cells = {(c["model"], c["cotenant"], c["load"]): c for c in c1["cells"]}
rows = []
for m in ORDER:
    for nb in ("lat_d1", "lat_d2", "lat_h1", "lat_h4"):
        for L in (0.35, 0.6):
            c = cells[(m, nb, L)]
            rows.append(f"{NICE[m] if (nb, L) == ('lat_d1', 0.35) else ''} & \\textsf{{{nb.replace('_', chr(92) + '_')}}} & {L} & " +
                        " & ".join(f(c[a]["miss"], 2) for a in ARMS) + " & " + " & ".join(f(c[a]["dmiss15"]) for a in ARMS) +
                        f" & {f(c['yield3']['margin'], 2)}\\\\")
    rows.append("\\addlinespace[1pt]")
c2 = S["c2"]
for c in c2["cells_detail"]:
    rows.append(f"{NICE['yolov8n_seg'] if (c['cotenant'], c['load']) == ('lat_d1', 0.35) else ''} & "
                f"\\textsf{{{c['cotenant'].replace('_', chr(92) + '_')}}} & {c['load']} & " +
                " & ".join(f(c[a]["miss"], 2) for a in ARMS) + " & " + " & ".join(f(c[a]["dmiss15"]) for a in ARMS) +
                f" & {f(c['yield3']['margin'], 2)}\\\\")
T["cells"] = ("\\begin{table*}[!t]\n\\caption{Deadline test per cell (mean of three repetitions): the service's own misses "
              "(\\%) and the neighbour's jobs past 1.5 times its p99 alone (\\%) per arm, and the margin of the gate "
              "with the budget loop, averaged over the 0.25-s periods in which it yielded (multiples of the SLO, base 0.10). Last block: YOLOv8n-seg, measured after its "
              "check (Section~\\ref{sup:r24}).}\n\\label{tab:r24cells}\n\\centering\n\\scriptsize\n"
              "\\setlength{\\tabcolsep}{2.6pt}\n\\begin{tabular}{@{}llr*{5}{r}@{\\hspace{8pt}}*{5}{r}@{\\hspace{8pt}}r@{}}\n\\toprule\n"
              "& & & \\multicolumn{5}{c}{Own misses (\\%)} & \\multicolumn{5}{c}{Neighbour jobs late (\\%)} & \\\\\n"
              "\\cmidrule(lr){4-8}\\cmidrule(lr){9-13}\n"
              "Service & Neighbour & Load & none & no waits & gate & loop & MPS & none & no waits & gate & loop & MPS & Margin\\\\\n"
              "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


P = json.load(open(os.path.join(R, "r24_policy_exploratory.json")))
PN = [("typed (no yielding)", "none"), ("nowait (no waits)", "no waits"), ("yield2 for all", "gate, all models"),
      ("yield3 for all (registered arm)", "loop, all models"), ("check + yield2", "gate, check"),
      ("check + yield3", "loop, check"), ("mps-low", "MPS low")]
rows = [f"{name} & {f(P['policies'][k]['late'])} & {f(P['policies'][k]['miss'], 2)} & {P['policies'][k]['within_budget']} & "
        f"{f(P['policies'][k]['r99'], 2)}\\\\" for k, name in PN]
T["policy"] = ("\\begin{table}[!t]\n\\caption{The deadline test's cells read as policies (exploratory, "
               "\\texttt{explore\\_r24\\_policy.py}): with the check, a model it admits runs the gate or the loop and "
               "YOLO11n-seg, which it refuses, runs without yielding. Means over the 48 cells: neighbour jobs late at 1.5 "
               "times alone p99 (\\%), own misses (\\%), cells within the 2\\% budget, and neighbour p99 relative to "
               "alone.}\n\\label{tab:r24policy}\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
               "\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\nPolicy & Late & Own & ${\\leq}2\\%$ & p99\\\\\n\\midrule\n" +
               "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


rows = []
for m in ("yolo11n", "deit_tiny", "efficientnet_lite0"):
    v = S["c3"][f"r24c3_xuser_{m}.jsonl"]["arms"]
    for arm, (ks, ko) in (("none", ("same:typed", "other:typed")), ("no waits", ("same:nowait", "other:nowait")),
                          ("loop", ("same:yield3", "other:yield3")), ("MPS low", ("same:mps-low", "other:mps-low-x"))):
        a, b = v[ks], v[ko]
        rows.append(f"{NICE[m] if arm == 'none' else ''} & {arm} & {f(a['miss'], 2)} & {f(a['dmiss15'])} & {f(a['r99'], 2)} & "
                    f"{f(b['miss'], 2)} & {f(b['dmiss15'])} & {f(b['r99'], 2)}\\\\")
    rows.append("\\addlinespace[1pt]")
T["xuser"] = ("\\begin{table}[!t]\n\\caption{Cross-user demonstration next to \\textsf{lat\\_h4} at load 0.35, means of three "
              "repetitions: own misses (\\%), neighbour jobs late at 1.5 times alone p99 (\\%), and neighbour p99 "
              "relative to alone, with the neighbour run by the service's user (same) or by a second user (other). MPS "
              "low, other: the service at low priority in its MPS server, the neighbour outside MPS.}\n"
              "\\label{tab:r24xuser}\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
              "\\begin{tabular}{@{}llrrrrrr@{}}\n\\toprule\n& & \\multicolumn{3}{c}{Same user} & \\multicolumn{3}{c}{Other user}\\\\\n"
              "\\cmidrule(lr){3-5}\\cmidrule(l){6-8}\nService & Arm & Own & Late & p99 & Own & Late & p99\\\\\n\\midrule\n" +
              "\n".join(rows[:-1]) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

out = "\n".join(f"%%R24:{k}%%\n{v}" for k, v in T.items())
open(os.path.join(HERE, "r24_tables.tex"), "w", encoding="utf-8").write(out)
print("wrote", list(T))
