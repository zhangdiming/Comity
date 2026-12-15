import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
S = json.load(open(os.path.join(HERE, "results", "r30_summary.json")))
RAW = [json.loads(l) for l in open(os.path.join(HERE, "results", "r30_admit_stats.jsonl"))]

MODELS = [
    ("deit_tiny", "DeiT-Tiny"),
    ("efficientnet_lite0", "EfficientNet-L0"),
    ("mobilenetv3_small", "MobileNetV3-S"),
    ("yolov8n", "YOLOv8n"),
    ("yolo11n", "YOLO11n"),
    ("yolov8n_seg", "YOLOv8n-seg"),
    ("yolo11n_seg", "YOLO11n-seg"),
    ("yolov8s", "YOLOv8s (refused)"),
    ("yolo11s", "YOLO11s (refused)"),
]

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.0,
    "axes.titlesize": 8.4,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(7.15, 3.35), sharey=True,
    gridspec_kw={"width_ratios": [1.14, 1.0], "wspace": 0.24},
)

ys = np.array([9.4, 8.4, 7.4, 6.4, 5.4, 4.4, 3.4, 1.75, 0.75])

c_fix = "#555555"
c_nw = "#888888"
c_re = "#14936A"
c_cf = "#2A78D6"
c_ref = "#D95F02"
c_mps = "#7B3294"


def exact_mean(m, rt, key):
    sub = [100.0 * r[key] for r in RAW if r["model"] == m and r["rt"] == rt]
    return float(np.mean(sub)) if sub else None


ax1.axhline(2.58, color="#AAAAAA", lw=0.8, ls="--")
ax1.text(20.6, 2.74, "Admitted (7): 9.8\u21925.6%, react 5.7%, MPS 1.2%",
         fontsize=6.4, color="#2A78D6", ha="right", va="bottom")
ax1.text(20.6, 2.40, "Refused (2 heavy s-tier): policy retains fixed",
         fontsize=6.4, color="#B84A00", ha="right", va="top")

for idx, (m, label) in enumerate(MODELS):
    y = ys[idx]
    admitted = m in S["admitted_models"]
    v_fix = exact_mean(m, "fixed-no-yield", "dmiss_period_mean")
    v_nw = exact_mean(m, "comity-nowait", "dmiss_period_mean")
    v_re = exact_mean(m, "comity-reactive", "dmiss_period_mean")
    v_cf = exact_mean(m, "comity-full", "dmiss_period_mean")
    v_mp = exact_mean(m, "mps-low", "dmiss_period_mean")

    col = c_cf if admitted else c_ref
    ax1.plot([v_cf, v_fix], [y, y], color=col, lw=1.6, alpha=0.85, zorder=2)
    ax1.scatter([v_fix], [y], s=26, facecolors="white", edgecolors=c_fix, linewidths=1.0, zorder=4,
                label="fixed" if idx == 0 else None)
    if v_nw is not None:
        ax1.scatter([v_nw], [y], s=22, marker="D", facecolors="white", edgecolors=c_nw, linewidths=0.9, zorder=3,
                    label="no-wait" if idx == 0 else None)
    if v_re is not None:
        ax1.scatter([v_re], [y], s=24, marker="^", color=c_re, zorder=5,
                    label="reactive" if idx == 0 else None)
    ax1.scatter([v_cf], [y], s=28, color=col, zorder=6,
                label="Comity" if idx == 0 else None)
    ax1.scatter([v_mp], [y], s=26, marker="s", color=c_mps, zorder=6,
                label="MPS-low" if idx == 0 else None)

    delta = v_cf - v_fix
    dstr = "0.0" if abs(delta) < 0.05 else f"{delta:+.1f}"
    ax1.text(21.4, y, dstr, va="center", ha="left", fontsize=6.9, color=col, fontweight="bold")

ax1.text(21.4, 10.1, "$\\Delta$fix", va="bottom", ha="left", fontsize=6.9, color="#333333")
ax1.set_yticks(ys)
ax1.set_yticklabels([lbl for _, lbl in MODELS])
ax1.set_xlim(-0.5, 21.0)
ax1.set_ylim(0.1, 10.4)
ax1.set_xlabel("Natural-period misses, $D{=}P$ (%)")
ax1.set_title("(a) Neighbour $D{=}P$ misses (0\u20130.3% alone)", pad=6, fontweight="bold")
ax1.grid(axis="x", color="#E5E5E5", lw=0.6)


ax2.axhline(2.58, color="#AAAAAA", lw=0.8, ls="--")
ax2.axvline(2.0, color="#C0392B", lw=1.0, ls="--", zorder=1)
ax2.text(2.18, 10.05, "2% budget", color="#C0392B", fontsize=6.7, va="bottom")
ax2.text(12.1, 2.74, "Admitted: 19/21 \u22642% (policy 25/27)", fontsize=6.4, color="#2A78D6", ha="right", va="bottom")
ax2.text(12.1, 2.40, "Refused: unscreened 0/6 \u22642% (9.1\u201311.2%)", fontsize=6.4, color="#B84A00", ha="right", va="top")

for idx, (m, _) in enumerate(MODELS):
    y = ys[idx]
    admitted = m in S["admitted_models"]
    o_fix = exact_mean(m, "fixed-no-yield", "miss")
    o_nw = exact_mean(m, "comity-nowait", "miss")
    o_re = exact_mean(m, "comity-reactive", "miss")
    o_cf = exact_mean(m, "comity-full", "miss")
    o_mp = exact_mean(m, "mps-low", "miss")

    col = c_cf if admitted else c_ref
    if o_nw is not None:
        ax2.plot([o_fix, o_nw], [y, y], color="#BBBBBB", lw=2.4, zorder=2)
        ax2.plot([o_nw, o_cf], [y, y], color=col, lw=1.8, zorder=3)
    else:
        ax2.plot([o_fix, o_cf], [y, y], color=col, lw=1.8, ls=":", zorder=2)
    ax2.scatter([o_fix], [y], s=24, facecolors="white", edgecolors=c_fix, linewidths=1.0, zorder=5)
    if o_nw is not None:
        ax2.scatter([o_nw], [y], s=20, marker="D", facecolors="white", edgecolors=c_nw, linewidths=0.9, zorder=4)
    if o_re is not None:
        ax2.scatter([o_re], [y], s=22, marker="^", color=c_re, zorder=5)
    ax2.scatter([o_cf], [y], s=26, color=col, zorder=6)
    ax2.scatter([o_mp], [y], s=20, marker="s", color=c_mps, zorder=6)

    tag = f"{o_cf:.2f}%" if admitted else f"{o_cf:.2f}%*"
    ax2.text(12.5, y, tag, va="center", ha="left", fontsize=6.8, color=col, fontweight="bold")

ax2.text(12.5, 10.1, "Comity", va="bottom", ha="left", fontsize=6.9, color="#333333")
ax2.set_xlim(-0.4, 12.3)
ax2.set_xlabel("Service own SLO misses (%)")
ax2.set_title("(b) Own SLO misses (policy: 0.98% mean)", pad=6, fontweight="bold")
ax2.grid(axis="x", color="#E5E5E5", lw=0.6)

handles, labels = ax1.get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.54, 0.985), ncol=5,
           frameon=False, handletextpad=0.35, columnspacing=1.2)

plt.subplots_adjust(left=0.175, right=0.925, top=0.81, bottom=0.145)
out_pdf = os.path.join(ROOT, "figures", "fig_r30_admit.pdf")
plt.savefig(out_pdf)
print("wrote", out_pdf)
