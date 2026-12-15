import collections
import json
import numpy as np
from matplotlib.lines import Line2D
import paper_figures as P
from paper_figures import plt, R, TXT, INK, INK2, BLUE, ORANGE, save

MODELS_LIGHT = ["deit_tiny", "efficientnet_lite0", "mobilenetv3_small", "yolov8n", "yolo11n"]
MODELS_HEAVY = ["yolov8s", "yolo11s"]
NICE7 = dict(P.NICE, yolov8s="YOLOv8s", yolo11s="YOLO11s")


def _load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def fig_r29_coloc():
    S = json.load(open(f"{R}/r29_summary.json", encoding="utf-8"))
    rows = _load_jsonl(f"{R}/r29_coloc_stats.jsonl")
    pm = S["coloc_feasible_timeline"]["per_model"]

    dp_by = collections.defaultdict(list)
    for r in rows:
        dp_by[(r["model"], r["rt"])].append(r["dmiss_period_mean"] * 100.0)

    fig = plt.figure(figsize=(TXT, 2.42))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.44)
    a1 = fig.add_subplot(gs[0, 0])
    a2 = fig.add_subplot(gs[0, 1])

    ys_l = [-k for k in range(len(MODELS_LIGHT))]
    ys_h = [-(len(MODELS_LIGHT) + 0.85 + k) for k in range(len(MODELS_HEAVY))]
    all_m = list(zip(MODELS_LIGHT, ys_l)) + list(zip(MODELS_HEAVY, ys_h))
    sep_y = -(len(MODELS_LIGHT) - 0.08)


    for m, yy in all_m:
        light = m in MODELS_LIGHT
        a1.axhspan(yy - 0.44, yy + 0.44, color="#f6f9fd" if light else "#fdf6f2", lw=0, zorder=0)
        v_fix = pm[m]["fixed-no-yield"]["dmiss_period_pct"]
        v_nw = pm[m]["comity-nowait"]["dmiss_period_pct"]
        v_cf = pm[m]["comity-full"]["dmiss_period_pct"]

        a1.plot([v_cf, v_nw], [yy, yy], color=BLUE if light else ORANGE, lw=1.6, zorder=2, solid_capstyle="round")
        for j, x in enumerate(sorted(dp_by[(m, "comity-full")])):
            a1.scatter(x, yy + (j - 1) * 0.13, s=6, color="#84b3ea" if light else "#f3a382", ec="none", alpha=0.9, zorder=2.5)
        a1.scatter(v_fix, yy, s=21, marker="o", fc="white", ec="#7c7a72", lw=0.9, zorder=3.5)
        a1.scatter(v_nw, yy, s=18, marker="D", fc="white", ec=INK2, lw=0.8, zorder=4.0)
        a1.scatter(v_cf, yy, s=24, marker="o", fc=BLUE if light else ORANGE, ec="white", lw=0.4, zorder=4.5)

        delta = v_cf - v_nw
        d_str = f"\u2212{abs(delta):.1f}" if delta < 0 else f"+{delta:.1f}"
        a1.text(1.02, yy, d_str, transform=a1.get_yaxis_transform(), fontsize=6.3, va="center", ha="left",
                color=BLUE if light else ORANGE, fontweight="bold", clip_on=False)

    a1.axhline(sep_y, color="#c3c2b7", lw=0.5, ls="--", zorder=1)
    a1.text(13.8, sep_y + 0.14, "5 lighter models: 5.6 / 6.1\u21922.9%", fontsize=5.8, ha="right", va="bottom", color=BLUE)
    a1.text(13.8, sep_y - 0.14, "2 heavy s-tier: 11.6\u219210.1%", fontsize=5.8, ha="right", va="top", color=ORANGE)

    a1.set_yticks([yy for _, yy in all_m])
    a1.set_yticklabels([NICE7[m] for m, _ in all_m], fontsize=6.7)
    a1.set_ylim(min(ys_h) - 0.58, 0.72)
    a1.set_xlim(-0.4, 14.2)
    a1.set_xticks([0, 4, 8, 12])
    a1.set_xlabel("Natural-period misses, $D=P$ (%)")
    a1.spines["left"].set_visible(False)
    a1.tick_params(axis="y", length=0)
    a1.text(1.02, 0.56, r"$\Delta$nw", transform=a1.get_yaxis_transform(), fontsize=6.2, va="center", ha="left",
            color=INK2, clip_on=False)
    a1.set_title("(a) Neighbour $D=P$ misses (0\u20130.4% alone)", fontsize=7.3, fontweight="bold", loc="left", pad=12)

    h_a = [
        Line2D([0], [0], ls="", marker="o", ms=4.3, mfc="white", mec="#7c7a72", mew=0.9, label="fixed"),
        Line2D([0], [0], ls="", marker="D", ms=3.9, mfc="white", mec=INK2, mew=0.8, label="no-wait"),
        Line2D([0], [0], ls="", marker="o", ms=4.6, mfc=BLUE, mec="white", mew=0.4, label="Comity"),
    ]
    a1.legend(handles=h_a, ncol=3, loc="upper left", bbox_to_anchor=(-0.02, 1.07), fontsize=6.2,
              handletextpad=0.2, columnspacing=0.8, borderpad=0.0)


    a2.axvline(2.0, color="#c0392b", lw=0.75, ls="--", zorder=1)
    a2.axhline(sep_y, color="#c3c2b7", lw=0.5, ls="--", zorder=1)

    for m, yy in all_m:
        light = m in MODELS_LIGHT
        a2.axhspan(yy - 0.44, yy + 0.44, color="#f6f9fd" if light else "#fdf6f2", lw=0, zorder=0)
        m_fix = pm[m]["fixed-no-yield"]["miss_pct"]
        m_nw = pm[m]["comity-nowait"]["miss_pct"]
        m_cf = pm[m]["comity-full"]["miss_pct"]


        a2.plot([m_fix, m_nw], [yy, yy], color="#a9a79f", lw=1.4, zorder=2, solid_capstyle="butt")
        a2.plot([m_nw, m_cf], [yy, yy], color=BLUE if light else ORANGE, lw=1.9, zorder=2.5, solid_capstyle="round")
        a2.scatter(m_fix, yy, s=21, marker="o", fc="white", ec="#7c7a72", lw=0.9, zorder=3.5)
        a2.scatter(m_nw, yy, s=18, marker="D", fc="white", ec=INK2, lw=0.8, zorder=4.0)
        a2.scatter(m_cf, yy, s=24, marker="o", fc=BLUE if light else ORANGE, ec="white", lw=0.4, zorder=4.5)

        w_cost = m_cf - m_nw
        w_str = f"+{w_cost:.2f}" if w_cost >= 0 else f"\u2212{abs(w_cost):.2f}"
        a2.text(1.02, yy, w_str, transform=a2.get_yaxis_transform(), fontsize=6.3, va="center", ha="left",
                color=BLUE if w_cost < 1.0 else ORANGE, clip_on=False)

    a2.text(2.25, 0.36, "2% budget", fontsize=5.8, color="#c0392b", va="center", ha="left")
    a2.text(13.2, sep_y + 0.14, "13/15 runs \u22642% (fixed 15/15)", fontsize=5.8, ha="right", va="bottom", color=BLUE)
    a2.text(13.2, sep_y - 0.14, "gpud\u2192gpur alone >7.9% (0/6)", fontsize=5.8, ha="right", va="top", color=ORANGE)

    a2.set_yticks([yy for _, yy in all_m])
    a2.set_yticklabels(["" for _ in all_m])
    a2.set_ylim(min(ys_h) - 0.58, 0.72)
    a2.set_xlim(-0.4, 13.6)
    a2.set_xticks([0, 2, 6, 10])
    a2.set_xlabel("Service own SLO misses (%)")
    a2.spines["left"].set_visible(False)
    a2.tick_params(axis="y", length=0)
    a2.text(1.02, 0.56, r"$\Delta$wait", transform=a2.get_yaxis_transform(), fontsize=6.2, va="center", ha="left",
            color=INK2, clip_on=False)
    a2.set_title("(b) Own misses: switch vs. wait (+0.13 pp)", fontsize=7.3, fontweight="bold", loc="left", pad=12)

    save(fig, "fig_r29_coloc", width=TXT)


if __name__ == "__main__":
    fig_r29_coloc()
    print("wrote fig_r29_coloc")
