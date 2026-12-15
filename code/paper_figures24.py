import json
import numpy as np
import paper_figures as P
from paper_figures import plt, R, COL, INK, INK2, MUTED, GRID, BLUE, TASK, TMRK, TCOL, TLAB, FRAME, LEAF
from paper_figures import glyph, g_gate, g_sliders, g_mps, text_w, save, _thumb_array
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, DrawingArea, OffsetImage, HPacker, TextArea, PaddedBox

ARMS = [("typed", "no yielding"), ("nowait", "gate, no waits"), ("yield2", "gate"), ("yield3", "gate, budget loop"),
        ("mps-low", "MPS, low priority")]
OURS = {"yield2", "yield3"}


def fig_deadline():
    S = json.load(open(f"{R}/r24_summary.json"))["c1"]
    cells, per = S["cells"], S["secondary"]["arms"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL, 1.78), sharey=True,
                                 gridspec_kw=dict(width_ratios=[2.4, 1], wspace=0.24))
    rng = np.random.default_rng(7)
    ys = [-k for k in range(len(ARMS))]
    for (a, lab), yy in zip(ARMS, ys):
        if a in OURS:
            for ax in (a1, a2): ax.axhspan(yy - 0.5, yy + 0.5, color="#eef4fc", lw=0, zorder=0)
        for c in cells:
            t = TASK[c["model"]]
            a1.scatter(c[a]["dmiss15"], yy + rng.uniform(-0.28, 0.28), s=10, marker=TMRK[t], color=TCOL[t], ec="white",
                       lw=0.25, alpha=0.85, zorder=2)
        mu = per[a]["dmiss15"]
        a1.plot([mu, mu], [yy - 0.42, yy + 0.42], color=INK, lw=1.4, zorder=3, solid_capstyle="butt")
        a1.text(1.025, yy, f"{mu:.1f}", transform=a1.get_yaxis_transform(), fontsize=7, va="center", ha="left",
                color=INK, fontweight="bold" if a in OURS else "normal", clip_on=False)
        miss = per[a]["miss"]
        a2.barh(yy, miss, height=0.6, color=BLUE if a in OURS else "#b9b7ae", lw=0, zorder=2)
        a2.text(miss + 0.15, yy, f"{miss:.2f}", fontsize=7, va="center", ha="left", color=INK,
                bbox=dict(fc="#eef4fc" if a in OURS else "white", ec="none", pad=0.6), zorder=3)
    a1.set_yticks(ys); a1.set_yticklabels([l for _, l in ARMS], fontsize=7)
    a1.set_ylim(min(ys) - 0.6, 0.95)
    a1.set_xlim(-2, 82); a1.set_xticks([0, 20, 40, 60, 80])
    a1.set_xlabel("Neighbour jobs past deadline, per cell (%)")
    a2.axvline(2, color=MUTED, lw=0.6, ls=(0, (2, 2)), zorder=1)
    a2.text(2, 0.62, "budget", fontsize=7, ha="center", va="bottom", color=INK2)
    a2.set_xlim(0, 6.6); a2.set_xticks([0, 2, 4, 6]); a2.set_xlabel("Own miss (%)")
    for ax in (a1, a2): ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    a1.text(1.025, 0.62, "Mean", transform=a1.get_yaxis_transform(), fontsize=7, va="center", ha="left", color=INK2)
    G = {"typed": (g_sliders, 10, dict()), "nowait": (g_gate, 4, dict(c=MUTED)), "mps-low": (g_mps, 10, dict(low=True))}
    lw_ = max(text_w(l, 7) for _, l in ARMS) + 5
    for (a, _), yy in zip(ARMS, ys):
        fn, w, kw = G.get(a, (g_gate, 4, dict()))
        glyph(a1, fn, (0, yy), w, 7, xycoords=a1.get_yaxis_transform(), dx=-lw_ - 6, **kw)
    def mark(t):
        da = DrawingArea(5, 6, 0, 0); da.add_artist(Line2D([2.5], [3], ls="", marker=TMRK[t], color=TCOL[t], ms=4.0))
        return da
    def img(name):
        x = _thumb_array(name, 120)
        return PaddedBox(OffsetImage(x, zoom=6.5 / x.shape[0], interpolation="none"), pad=0, draw_frame=True,
                         patch_attrs=dict(lw=0.4, ec=INK2, fc="none"))
    T_ = lambda s: TextArea(s, textprops=dict(fontsize=7, color=INK))
    mean = DrawingArea(7, 6, 0, 0); mean.add_artist(Line2D([3.5, 3.5], [0, 6], color=INK, lw=1.4))
    items = [HPacker(children=[img(n), mark(t), T_(TLAB[t])], align="center", pad=0, sep=1.5)
             for t, n in (("det", FRAME), ("seg", FRAME), ("cls", LEAF))]
    items.append(HPacker(children=[mean, T_("mean")], align="center", pad=0, sep=1.5))
    leg = HPacker(children=items, align="center", pad=0, sep=6)
    a1.add_artist(AnnotationBbox(leg, (0, 1.0), xycoords="axes fraction", xybox=(-lw_ - 11, 4), boxcoords="offset points",
                                 box_alignment=(0, 0), frameon=False, pad=0, annotation_clip=False))
    save(fig, "fig_deadline", width=COL)


if __name__ == "__main__":
    fig_deadline(); print("wrote deadline")
