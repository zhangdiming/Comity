import collections
import json
import numpy as np
from matplotlib.lines import Line2D
import paper_figures as P
from paper_figures import plt, R, TXT, INK, INK2, MUTED, BLUE, ORANGE, TASK, save

MODELS_ADM = ["deit_tiny", "efficientnet_lite0", "mobilenetv3_small", "yolov8n", "yolo11n", "yolov8s", "yolo11s"]
MODELS_REF = ["yolo11n_seg", "yolov8n_seg"]
NICE9 = dict(P.NICE, yolov8s="YOLOv8s", yolo11s="YOLO11s", yolov8n_seg="YOLOv8n-seg")
CLS_MODELS = {"mobilenetv3_small", "efficientnet_lite0", "deit_tiny"}


def _load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def fig_r28_dvfs_sat():
    S = json.load(open(f"{R}/r28_summary.json", encoding="utf-8"))
    ds_rows = _load_jsonl(f"{R}/r28_dvfs_sat_stats.jsonl")

    tl_by = collections.defaultdict(list)
    for row in ds_rows:
        tl_by[(row["model"], row["rt"])].append(row["dmiss15_mean"] * 100.0)

    fig = plt.figure(figsize=(TXT, 2.52))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.38, 1.0], wspace=0.70)
    a1 = fig.add_subplot(gs[0, 0])
    a2 = fig.add_subplot(gs[0, 1])


    ys_adm = [-k for k in range(len(MODELS_ADM))]
    ys_ref = [-(len(MODELS_ADM) + 0.90 + k) for k in range(len(MODELS_REF))]
    all_models = list(zip(MODELS_ADM, ys_adm)) + list(zip(MODELS_REF, ys_ref))

    per_m = S["dvfs_sat_timeline"]["per_model"]
    for m, yy in all_models:
        adm = m in MODELS_ADM
        if adm:
            a1.axhspan(yy - 0.45, yy + 0.45, color="#f6f9fd", lw=0, zorder=0)
        v_no = per_m[m]["fixed-no-yield"]["dmiss15_pct"]
        v_full = per_m[m]["comity-full"]["dmiss15_pct"]
        m_no = per_m[m]["fixed-no-yield"]["miss_pct"]
        m_full = per_m[m]["comity-full"]["miss_pct"]

        a1.plot([v_full, v_no], [yy, yy], color=BLUE if adm else "#9d9b93", lw=1.6, zorder=2, solid_capstyle="round")
        for j, x in enumerate(sorted(tl_by[(m, "fixed-no-yield")])):
            a1.scatter(x, yy + (j - 2) * 0.085, s=5.5, color="#b9b7ae", ec="none", alpha=0.85, zorder=2.5)
        for j, x in enumerate(sorted(tl_by[(m, "comity-full")])):
            a1.scatter(x, yy + (j - 2) * 0.085, s=5.5, color="#84b3ea" if adm else "#b9b7ae", ec="none", alpha=0.9, zorder=2.5)
        a1.scatter(v_no, yy, s=21, marker="o", fc="white", ec="#7c7a72", lw=0.9, zorder=4)
        a1.scatter(v_full, yy, s=23, marker="o", fc=BLUE if adm else INK2, ec="white", lw=0.4, zorder=4.5)

        d_late = v_full - v_no
        d_own = m_full - m_no
        l_str = f"\u2212{abs(d_late):.1f}" if d_late < 0 else f"+{d_late:.1f}"
        o_str = f"+{d_own:.2f}" if d_own >= 0 else f"\u2212{abs(d_own):.2f}"
        a1.text(1.02, yy, l_str, transform=a1.get_yaxis_transform(), fontsize=6.3, va="center", ha="left",
                color=BLUE if adm else INK2, fontweight="bold" if adm else "normal", clip_on=False)
        a1.text(1.18, yy, o_str, transform=a1.get_yaxis_transform(), fontsize=6.3, va="center", ha="left",
                color=INK if abs(d_own) < 1.0 else ORANGE, clip_on=False)

    sep_y = -(len(MODELS_ADM) - 0.05)
    a1.axhline(sep_y, color="#c3c2b7", lw=0.5, ls="--", zorder=1)
    a1.text(77.2, sep_y + 0.14, "admitted (7): 49.2\u219236.5%, own +0.58 pp", fontsize=5.9, ha="right", va="bottom", color=BLUE)
    a1.text(77.2, sep_y - 0.14, "check-refused (2, seg.)", fontsize=5.9, ha="right", va="top", color=INK2)

    a1.set_yticks([yy for _, yy in all_models])
    a1.set_yticklabels([NICE9[m] for m, _ in all_models], fontsize=6.6)
    a1.set_ylim(min(ys_ref) - 0.6, 0.72)
    a1.set_xlim(18, 78)
    a1.set_xticks([20, 35, 50, 65])
    a1.set_xlabel("Neighbour jobs past deadline (%)")
    a1.spines["left"].set_visible(False)
    a1.tick_params(axis="y", length=0)
    a1.text(1.02, 0.56, r"$\Delta$Late", transform=a1.get_yaxis_transform(), fontsize=6.2, va="center", ha="left",
            color=INK2, clip_on=False)
    a1.text(1.18, 0.56, r"$\Delta$Own", transform=a1.get_yaxis_transform(), fontsize=6.2, va="center", ha="left",
            color=INK2, clip_on=False)
    a1.set_title("(a) Zero-GIL Comity, stock DVFS (seeds 51\u201355)", fontsize=7.4, fontweight="bold", loc="left", pad=12)

    h_a = [
        Line2D([0], [0], ls="", marker="o", ms=4.3, mfc="white", mec="#7c7a72", mew=0.9, label="fixed, no yield"),
        Line2D([0], [0], ls="", marker="o", ms=4.6, mfc=BLUE, mec="white", mew=0.4, label="zero-GIL Comity"),
    ]
    a1.legend(handles=h_a, ncol=2, loc="upper left", bbox_to_anchor=(-0.02, 1.07), fontsize=6.3,
              handletextpad=0.25, columnspacing=0.9, borderpad=0.0)


    be = S["be_engine_generalization"]
    dh = S["dram_hog_control"]

    rows_b = [
        ("YOLO11n\n(GPU BE)", [c["gap_pct"] for c in be["yolo11n_fp32"]["cells"]],
         [c["model"] in CLS_MODELS for c in be["yolo11n_fp32"]["cells"]],
         be["yolo11n_fp32"]["mean_gap_pct"], "9/10\n$p=.002$", True),
        ("EffNet-L0\n(GPU BE)", [c["gap_pct"] for c in be["efficientnet_lite0_fp32"]["cells"]],
         [c["model"] in CLS_MODELS for c in be["efficientnet_lite0_fp32"]["cells"]],
         be["efficientnet_lite0_fp32"]["mean_gap_pct"], "8/10\n$p=.032$", True),
        ("DRAM hog\n(0% GPU)", [-c["gpud_over_gpur_pct"] for c in dh["per_model"]],
         [c["model"] in CLS_MODELS for c in dh["per_model"]],
         -dh["mean_gpud_over_gpur_pct"], "4/6\n$p=1.0$", False),
    ]
    ys_b = [0, -1.15, -2.50]
    rng = np.random.default_rng(28)

    a2.axvline(0.0, color="#9d9b93", lw=0.7, ls="--", zorder=1)
    a2.axhline(-1.82, color="#c3c2b7", lw=0.5, ls=":", zorder=1)

    for (lab, vals, is_cls, mu, note, is_gpu), yy in zip(rows_b, ys_b):
        if is_gpu:
            a2.axhspan(yy - 0.48, yy + 0.48, color="#f6f9fd", lw=0, zorder=0)
        else:
            a2.axhspan(yy - 0.50, yy + 0.50, color="#fdf6f2", lw=0, zorder=0)
        for v, cls_flag in zip(vals, is_cls):
            jit = rng.uniform(-0.22, 0.22)
            mrk = "o" if cls_flag else "s"
            col = "#5c92d8" if (is_gpu and cls_flag) else (BLUE if is_gpu else ("#7c7a72" if cls_flag else ORANGE))
            a2.scatter(v, yy + jit, s=15, marker=mrk, color=col, ec="white", lw=0.35, alpha=0.92, zorder=3)
        a2.plot([mu, mu], [yy - 0.36, yy + 0.36], color=BLUE if is_gpu else ORANGE, lw=1.8, zorder=4, solid_capstyle="butt")
        m_str = f"+{mu:.1f}%" if mu >= 0 else f"\u2212{abs(mu):.1f}%"
        a2.text(1.03, yy + 0.16, m_str, transform=a2.get_yaxis_transform(), fontsize=6.3, va="center", ha="left",
                color=BLUE if is_gpu else ORANGE, fontweight="bold", clip_on=False)
        a2.text(1.03, yy - 0.20, note, transform=a2.get_yaxis_transform(), fontsize=5.7, va="center", ha="left",
                color=INK2, linespacing=1.05, clip_on=False)

    a2.set_yticks(ys_b)
    a2.set_yticklabels([r[0] for r in rows_b], fontsize=6.4)
    a2.set_ylim(-3.12, 0.62)
    a2.set_xlim(-16, 23)
    a2.set_xticks([-10, 0, 10, 20])
    a2.set_xlabel("Co-tenant gain, gpur over gpud (%)")
    a2.spines["left"].set_visible(False)
    a2.tick_params(axis="y", length=0)
    a2.text(1.03, 0.48, "Mean", transform=a2.get_yaxis_transform(), fontsize=6.2, va="center", ha="left",
            color=INK2, clip_on=False)
    a2.set_title("(b) New GPU BE engines vs. DRAM hog", fontsize=7.4, fontweight="bold", loc="left", pad=12)

    h_b = [
        Line2D([0], [0], ls="", marker="o", ms=3.9, mfc="#7c7a72", mec="white", mew=0.3, label="224\u00d7224 cls"),
        Line2D([0], [0], ls="", marker="s", ms=3.9, mfc=ORANGE, mec="white", mew=0.3, label="640\u00d7640 det/seg"),
    ]
    a2.legend(handles=h_b, ncol=2, loc="upper left", bbox_to_anchor=(-0.02, 1.07), fontsize=6.2,
              handletextpad=0.2, columnspacing=0.7, borderpad=0.0)

    save(fig, "fig_r28_dvfs_sat", width=TXT)


if __name__ == "__main__":
    fig_r28_dvfs_sat()
    print("wrote fig_r28_dvfs_sat")
