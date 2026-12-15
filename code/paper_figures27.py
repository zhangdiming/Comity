import collections
import json
import numpy as np
import paper_figures as P
from paper_figures import plt, R, TXT, INK, INK2, MUTED, GRID, BLUE, ORANGE, TASK, TMRK, TCOL, save

MODELS_ADM = ["deit_tiny", "efficientnet_lite0", "mobilenetv3_small", "yolov8n", "yolo11n", "yolov8s", "yolo11s"]
MODELS_REF = ["yolo11n_seg", "yolov8n_seg"]
NICE9 = dict(P.NICE, yolov8s="YOLOv8s", yolo11s="YOLO11s", yolov8n_seg="YOLOv8n-seg")
TASK9 = dict(TASK, yolov8s="det", yolo11s="det", yolov8n_seg="seg")


def _load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def fig_r27_unified():
    S = json.load(open(f"{R}/r27_summary.json", encoding="utf-8"))
    tl_rows = _load_jsonl(f"{R}/r27_tl_stats.jsonl")
    dr_rows = _load_jsonl(f"{R}/r27_drift_cells.jsonl")


    tl_by = collections.defaultdict(list)
    for row in tl_rows:
        tl_by[(row["model"], row["rt"])].append(row["dmiss15_mean"] * 100.0)


    dr_cell = collections.defaultdict(list)
    for row in dr_rows:
        if row.get("part") != "drift":
            continue
        dr_cell[(row["arm"], row["model"], row["cotenant"], row["load"])].append(row["ct_dmiss1.5"] * 100.0)

    fig = plt.figure(figsize=(TXT, 2.38))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.42)
    a1 = fig.add_subplot(gs[0, 0])
    a2 = fig.add_subplot(gs[0, 1])


    ys_adm = [-k for k in range(len(MODELS_ADM))]
    ys_ref = [-(len(MODELS_ADM) + 0.90 + k) for k in range(len(MODELS_REF))]
    all_models = list(zip(MODELS_ADM, ys_adm)) + list(zip(MODELS_REF, ys_ref))

    per_m = S["timeline"]["per_model"]
    for m, yy in all_models:
        adm = m in MODELS_ADM
        if adm:
            a1.axhspan(yy - 0.45, yy + 0.45, color="#f6f9fd", lw=0, zorder=0)
        v_no = per_m[m]["fixed-no-yield"]["dmiss15_pct"]
        v_full = per_m[m]["comity-full"]["dmiss15_pct"]

        a1.plot([v_full, v_no], [yy, yy], color=BLUE if adm else "#9d9b93", lw=1.6, zorder=2, solid_capstyle="round")

        for j, x in enumerate(sorted(tl_by[(m, "fixed-no-yield")])):
            a1.scatter(x, yy + (j - 1) * 0.14, s=7, color="#b9b7ae", ec="none", alpha=0.85, zorder=2.5)
        for j, x in enumerate(sorted(tl_by[(m, "comity-full")])):
            a1.scatter(x, yy + (j - 1) * 0.14, s=7, color="#84b3ea" if adm else "#b9b7ae", ec="none", alpha=0.9, zorder=2.5)

        if adm and "noloop" in per_m[m]:
            v_nl = per_m[m]["noloop"]["dmiss15_pct"]
            a1.scatter(v_nl, yy, s=16, marker="D", fc="white", ec=INK2, lw=0.7, zorder=3.5)

        a1.scatter(v_no, yy, s=22, marker="o", fc="white", ec="#7c7a72", lw=0.9, zorder=4)
        a1.scatter(v_full, yy, s=24, marker="o", fc=BLUE if adm else INK2, ec="white", lw=0.4, zorder=4.5)

        delta = v_full - v_no
        d_str = f"\u2212{abs(delta):.1f}" if delta < 0 else f"+{delta:.1f}"
        a1.text(1.02, yy, d_str, transform=a1.get_yaxis_transform(), fontsize=6.8, va="center", ha="left",
                color=BLUE if adm else INK2, fontweight="bold" if adm else "normal", clip_on=False)


    sep_y = -(len(MODELS_ADM) - 0.05)
    a1.axhline(sep_y, color="#c3c2b7", lw=0.5, ls="--", zorder=1)
    a1.text(74.2, sep_y + 0.14, "check-admitted (7): 50.3\u219236.5%", fontsize=6.3, ha="right", va="bottom", color=BLUE)
    a1.text(74.2, sep_y - 0.14, "check-refused (2, seg.)", fontsize=6.3, ha="right", va="top", color=INK2)

    a1.set_yticks([yy for _, yy in all_models])
    a1.set_yticklabels([NICE9[m] for m, _ in all_models], fontsize=7)
    a1.set_ylim(min(ys_ref) - 0.6, 0.72)
    a1.set_xlim(15, 75)
    a1.set_xticks([20, 35, 50, 65])
    a1.set_xlabel("Neighbour jobs past deadline (%)")
    a1.spines["left"].set_visible(False)
    a1.tick_params(axis="y", length=0)
    a1.text(1.02, 0.56, r"$\Delta$ pp", transform=a1.get_yaxis_transform(), fontsize=6.8, va="center", ha="left",
            color=INK2, clip_on=False)
    a1.set_title("(a) Unified Comity, stock GPU DVFS (seeds 46\u201348)", fontsize=7.6, fontweight="bold", loc="left", pad=12)


    from matplotlib.lines import Line2D
    h_a = [
        Line2D([0], [0], ls="", marker="o", ms=4.5, mfc="white", mec="#7c7a72", mew=0.9, label="fixed, no yield"),
        Line2D([0], [0], ls="", marker="D", ms=4.0, mfc="white", mec=INK2, mew=0.7, label="unlooped"),
        Line2D([0], [0], ls="", marker="o", ms=4.8, mfc=BLUE, mec="white", mew=0.4, label="unified Comity"),
    ]
    a1.legend(handles=h_a, ncol=3, loc="upper left", bbox_to_anchor=(-0.02, 1.07), fontsize=6.5,
              handletextpad=0.25, columnspacing=0.9, borderpad=0.0)


    dr_arms = [("typed", "no yielding"), ("static-grid", "static grid"), ("pll-grid", "job-mark track")]
    dr_ys = [0, -1, -2]
    rng = np.random.default_rng(11)
    dr_models = ["deit_tiny", "yolov8n", "yolo11n"]
    m_mrk = {"deit_tiny": "o", "yolov8n": "s", "yolo11n": "^"}
    m_col = {"deit_tiny": "#b3b1a8", "yolov8n": MUTED, "yolo11n": INK2}

    for (arm, lab), yy in zip(dr_arms, dr_ys):
        ours = arm == "pll-grid"
        if ours:
            a2.axhspan(yy - 0.44, yy + 0.44, color="#eef4fc", lw=0, zorder=0)
        for m in dr_models:
            vals = [float(np.mean(v)) for (a_, m_, _, _), v in sorted(dr_cell.items()) if a_ == arm and m_ == m]
            for v in vals:
                a2.scatter(v, yy + rng.uniform(-0.22, 0.22), s=15, marker=m_mrk[m], color=m_col[m],
                           ec="white", lw=0.3, alpha=0.9, zorder=2.5)
        mu = S["drift_cells"]["arms"][arm]["dmiss15_pct"]
        r99 = S["drift_cells"]["arms"][arm]["r99"]
        a2.plot([mu, mu], [yy - 0.36, yy + 0.36], color=BLUE if ours else INK, lw=1.7, zorder=3.5, solid_capstyle="butt")
        a2.text(1.03, yy, f"{mu:.1f}%", transform=a2.get_yaxis_transform(), fontsize=6.8, va="center", ha="left",
                color=BLUE if ours else INK, fontweight="bold" if ours else "normal", clip_on=False)
        a2.text(1.25, yy, f"{r99:.2f}\u00d7", transform=a2.get_yaxis_transform(), fontsize=6.8, va="center", ha="left",
                color=BLUE if ours else INK2, fontweight="bold" if ours else "normal", clip_on=False)

    a2.set_yticks(dr_ys)
    a2.set_yticklabels([lab for _, lab in dr_arms], fontsize=7)
    a2.set_ylim(-2.55, 0.65)
    a2.set_xlim(-1, 56)
    a2.set_xticks([0, 15, 30, 45])
    a2.set_xlabel("Neighbour jobs past deadline, per cell (%)")
    a2.spines["left"].set_visible(False)
    a2.tick_params(axis="y", length=0)
    a2.text(1.03, 0.48, "Mean", transform=a2.get_yaxis_transform(), fontsize=6.8, va="center", ha="left", color=INK2, clip_on=False)
    a2.text(1.25, 0.48, "p99", transform=a2.get_yaxis_transform(), fontsize=6.8, va="center", ha="left", color=INK2, clip_on=False)
    a2.set_title("(b) +600 ppm drift over 12 s (12 cells)", fontsize=7.6, fontweight="bold", loc="left", pad=12)

    h_b = [
        Line2D([0], [0], ls="", marker="o", ms=4.0, mfc=m_col["deit_tiny"], mec="white", mew=0.3, label="DeiT-Tiny"),
        Line2D([0], [0], ls="", marker="s", ms=4.0, mfc=m_col["yolov8n"], mec="white", mew=0.3, label="YOLOv8n"),
        Line2D([0], [0], ls="", marker="^", ms=4.3, mfc=m_col["yolo11n"], mec="white", mew=0.3, label="YOLO11n"),
    ]
    a2.legend(handles=h_b, ncol=3, loc="upper left", bbox_to_anchor=(-0.02, 1.07), fontsize=6.4,
              handletextpad=0.2, columnspacing=0.75, borderpad=0.0)


    a2.text(55.5, -1.62, "11/12 cells lower, $p=0.0012$", fontsize=6.2, ha="right", va="top", color=BLUE)

    save(fig, "fig_r27_unified", width=TXT)


if __name__ == "__main__":
    fig_r27_unified()
    print("wrote fig_r27_unified")
