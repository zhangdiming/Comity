import collections, glob, gzip, io, json, os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

C = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(C, "results"); F = os.path.join(C, "..", "figures")
CACHE = os.path.join(F, "src", "cache")
COL, TXT = 3.5, 7.16
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "custom", "mathtext.rm": "STIXGeneral",
    "mathtext.it": "STIXGeneral:italic", "mathtext.bf": "STIXGeneral:bold", "mathtext.sf": "Liberation Sans",
    "mathtext.fallback": "stix", "font.size": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.titlesize": 8,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42,
    "axes.edgecolor": "#3a3936", "xtick.color": "#3a3936", "ytick.color": "#3a3936",
    "axes.labelcolor": "#1b1b1a", "text.color": "#1b1b1a", "lines.linewidth": 1.2})
INK, INK2, MUTED, GRID = "#1b1b1a", "#52514e", "#8c8b87", "#e4e3de"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
TCOL = {"cls": "#b3b1a8", "det": MUTED, "seg": INK2}; TMRK = {"cls": "o", "det": "s", "seg": "^"}
TLAB = {"cls": "classification", "det": "detection", "seg": "segmentation"}
MODELS = ["mobilenetv3_small", "efficientnet_lite0", "deit_tiny", "yolov8n", "yolo11n", "yolo11n_seg"]
NICE = {"mobilenetv3_small": "MobileNetV3-S", "efficientnet_lite0": "EfficientNet-L0", "deit_tiny": "DeiT-Tiny",
        "yolov8n": "YOLOv8n", "yolo11n": "YOLO11n", "yolo11n_seg": "YOLO11n-seg"}
TASK = {"mobilenetv3_small": "cls", "efficientnet_lite0": "cls", "deit_tiny": "cls", "yolov8n": "det", "yolo11n": "det",
        "yolo11n_seg": "seg"}


def sf(s):

    return r"$\mathsf{" + s.replace("_", r"\_").replace("-", r"\text{-}") + "}$"


def it(s):
    return r"$\mathit{" + s.replace("-", r"\text{-}") + "}$"


def _tight_width(fig, pad):

    b = io.BytesIO(); fig.savefig(b, format="pdf", bbox_inches="tight", pad_inches=pad)
    return float(re.search(rb"/MediaBox \[ *0 0 ([0-9.]+)", b.getvalue()).group(1)) / 72


def save(fig, name, width=None, pad=0.01):

    if width:
        def at(w): fig.set_figwidth(w); return _tight_width(fig, pad)
        lo, hi = 0.5 * width, 1.6 * width
        if not at(lo) <= width <= at(hi): raise ValueError(f"{name}: cannot fit {width} in")
        for _ in range(18):
            mid = (lo + hi) / 2
            if at(mid) < width: lo = mid
            else: hi = mid
        print(f"{name}: figure {hi:.3f} in -> tight {at(hi):.3f} in")
    fig.savefig(os.path.join(F, name + ".pdf"), bbox_inches="tight", pad_inches=pad, dpi=600)
    plt.close(fig)


def panel(ax, s, x=-0.02, y=1.02, **kw):
    ax.text(x, y, s, transform=ax.transAxes, ha="left", va="bottom", fontsize=8, fontweight="bold", **kw)


from matplotlib.offsetbox import AnnotationBbox, DrawingArea, OffsetImage
from matplotlib.patches import Circle, FancyBboxPatch, Polygon
IMG = os.path.join(F, "src", "img")
FRAME, LEAF = "cwd12_20210904_iPhoneSE_YL_108.jpg", "pv_00960_0.jpg"
_THUMBS = {}


def _thumb_array(name, px):
    if (name, px) not in _THUMBS:
        from PIL import Image
        im = Image.open(os.path.join(IMG, name)).convert("RGB"); s = px / max(im.size)
        _THUMBS[(name, px)] = np.asarray(im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))), Image.LANCZOS))
    return _THUMBS[(name, px)]


def thumb(ax, name, xy, h_pt, xycoords="data", dx=0, dy=0, align=(0.5, 0.5), px=120):

    a = _thumb_array(name, px)
    ab = AnnotationBbox(OffsetImage(a, zoom=h_pt / a.shape[0], interpolation="none"), xy, xycoords=xycoords, xybox=(dx, dy),
                        boxcoords="offset points", box_alignment=align, frameon=True, pad=0, annotation_clip=False,
                        bboxprops=dict(lw=0.4, ec=INK2, fc="none"))
    ax.add_artist(ab); return ab


def glyph(ax, fn, xy, w, h, xycoords="data", dx=0, dy=0, align=(0.5, 0.5), **kw):

    da = DrawingArea(w, h, 0, 0, clip=False); fn(da, w, h, **kw)
    ab = AnnotationBbox(da, xy, xycoords=xycoords, xybox=(dx, dy), boxcoords="offset points", box_alignment=align,
                        frameon=False, pad=0, annotation_clip=False)
    ax.add_artist(ab); return ab


def text_w(s, size, family="STIXGeneral"):

    from matplotlib.textpath import TextPath
    from matplotlib.font_manager import FontProperties
    return TextPath((0, 0), s, size=size, prop=FontProperties(family=family)).get_extents().width


def g_periodic(da, w, h, hz=None, n=4, c=ORANGE):

    da.add_artist(Line2D([0, w], [0.3, 0.3], color=MUTED, lw=0.4))
    sp = w * 10 / hz if hz else (w - 2) / max(n - 1, 1); pw = min(1.0, 0.5 * sp)
    xs = np.arange(0.5, w - pw, sp) if hz else np.linspace(0.6, w - 1.4, n)
    for x in xs: da.add_artist(Rectangle((x, 0.3), pw, h - 0.5, fc=c, ec="none"))


def g_besteffort(da, w, h, duty=None, c=ORANGE):

    if duty is None:
        n = 5; bw = w / n
        for i in range(n): da.add_artist(Rectangle((i * bw, 0.3), bw - 0.5, h - 0.5, fc=c, ec="none", alpha=1 if i % 2 == 0 else 0.6))
        return
    da.add_artist(Line2D([0, w], [0.3, 0.3], color=MUTED, lw=0.4))
    for k in range(2):
        x0 = k * w / 2; da.add_artist(Rectangle((x0, 0.3), duty * w / 2, h - 0.5, fc=c, ec="none"))
        da.add_artist(Line2D([x0, x0], [0, h], color=MUTED, lw=0.4))
    da.add_artist(Line2D([w, w], [0, h], color=MUTED, lw=0.4))


def g_gate(da, w, h, c=BLUE):

    pw = min(w, 2.6); x0 = (w - pw) / 2; n = 6
    for i in range(n): da.add_artist(Rectangle((x0, i * (h - 1.2) / n), pw, (h - 1.2) / n, fc=c if i % 2 == 0 else "white", ec="none"))
    da.add_artist(Rectangle((x0, 0), pw, h - 1.2, fc="none", ec=c, lw=0.4))
    da.add_artist(Circle((w / 2, h - 1.0), 0.9, fc=INK2, ec="none"))


def g_sliders(da, w, h, c=AQUA, vals=(0.67, 0.5, 0.6)):

    for i, v in enumerate(vals):
        y = h - 1.2 - i * (h - 2.4) / 2
        da.add_artist(Line2D([0.6, w - 0.6], [y, y], color="#c3c2b7", lw=0.9, solid_capstyle="round"))
        da.add_artist(Circle((0.6 + v * (w - 1.2), y), 1.05, fc=c, ec="white", lw=0.3))


def g_sawtooth(da, w, h, c=INK2):

    xs, ys, y = [0], [0.4 * h], 0.4 * h
    for x in np.linspace(w / 3, w, 3):
        xs += [x, x]; ys += [h - 0.5, 0.45 * h]
    da.add_artist(Line2D(xs[:-1], ys[:-1], color=c, lw=0.7, solid_joinstyle="miter"))


def g_mps(da, w, h, low=False):

    da.add_artist(FancyBboxPatch((0.3, 0.3), w - 0.6, h - 0.6, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec=INK2, lw=0.45))
    bh = (h - 2.6) / 2
    da.add_artist(Rectangle((1.4, h / 2 + 0.3), w - 2.8, bh, fc=ORANGE, ec="none"))
    da.add_artist(Rectangle((1.4, 1.3), (w - 2.8) * (0.55 if low else 1), bh, fc=BLUE, ec="none"))


def g_chip(da, w, h, c=INK2):

    s = min(w, h) - 2; x0, y0 = (w - s) / 2, (h - s) / 2
    for t in (0.3, 0.7):
        for (a, b) in [((x0 + t * s, y0 - 1), (x0 + t * s, y0)), ((x0 + t * s, y0 + s), (x0 + t * s, y0 + s + 1)),
                       ((x0 - 1, y0 + t * s), (x0, y0 + t * s)), ((x0 + s, y0 + t * s), (x0 + s + 1, y0 + t * s))]:
            da.add_artist(Line2D([a[0], b[0]], [a[1], b[1]], color=MUTED, lw=0.4))
    da.add_artist(Rectangle((x0, y0), s, s, fc="white", ec=c, lw=0.5))
    da.add_artist(Rectangle((x0 + 0.28 * s, y0 + 0.28 * s), 0.44 * s, 0.44 * s, fc="#c3c2b7", ec="none"))


def g_bolt(da, w, h, c=INK2):

    pts = [(0.62, 1.0), (0.18, 0.45), (0.46, 0.45), (0.36, 0.0), (0.82, 0.58), (0.54, 0.58)]
    da.add_artist(Polygon([(x * w, y * h) for x, y in pts], closed=True, fc=c, ec="none"))


def g_tile(da, w, h, kind="resize", fc=BLUE):

    da.add_artist(FancyBboxPatch((0, 0), w, h, boxstyle="round,pad=0,rounding_size=1.3", fc=fc, ec="none"))
    if kind == "decode":
        for i in range(3):
            for j in range(3):
                kw = dict(fc="white", ec="none") if (i + j) % 2 == 0 else dict(fc="none", ec="white", lw=0.35)
                da.add_artist(Rectangle((0.2 * w + i * 0.22 * w, 0.2 * h + j * 0.22 * h), 0.16 * w, 0.16 * h, **kw))
    else:
        da.add_artist(Rectangle((0.18 * w, 0.18 * h), 0.64 * w, 0.64 * h, fc="none", ec="white", lw=0.5))
        da.add_artist(Rectangle((0.18 * w, 0.18 * h), 0.32 * w, 0.32 * h, fc="white", ec="none"))
        da.add_artist(Line2D([0.8 * w, 0.55 * w], [0.8 * h, 0.55 * h], color="white", lw=0.6))
        da.add_artist(Polygon([(0.5 * w, 0.5 * h), (0.68 * w, 0.56 * h), (0.56 * w, 0.68 * h)], closed=True, fc="white", ec="none"))


def _icon_stage(ov, kind, x, y, s, fc):

    from matplotlib.patches import FancyBboxPatch, Circle
    ov.add_patch(FancyBboxPatch((x, y), s, s, boxstyle="round,pad=0,rounding_size=0.018", fc=fc, ec="none", zorder=5))
    c = "white" if kind in ("decode", "infer") else INK2
    u = lambda a, b: (x + a * s, y + b * s)
    if kind == "decode":
        for i in range(3):
            for j in range(3):
                if (i + j) % 2 == 0: ov.add_patch(Rectangle(u(.2 + i * .22, .2 + j * .22), .16 * s, .16 * s, fc=c, ec="none", zorder=6))
                else: ov.add_patch(Rectangle(u(.2 + i * .22, .2 + j * .22), .16 * s, .16 * s, fc="none", ec=c, lw=0.35, zorder=6))
    elif kind == "resize":
        ov.add_patch(Rectangle(u(.18, .18), .64 * s, .64 * s, fc="none", ec=c, lw=0.5, zorder=6))
        ov.add_patch(Rectangle(u(.18, .18), .32 * s, .32 * s, fc=c, ec="none", zorder=6))
        ov.annotate("", xy=u(.53, .53), xytext=u(.8, .8), zorder=7,
                    arrowprops=dict(arrowstyle="-|>,head_length=0.18,head_width=0.11", color=c, lw=0.5, shrinkA=0, shrinkB=0))
    elif kind == "infer":
        L = [(.22, .25), (.22, .5), (.22, .75)]; R = [(.78, .37), (.78, .63)]
        for p in L:
            for q in R: ov.plot(*zip(u(*p), u(*q)), color=c, lw=0.35, zorder=6, solid_capstyle="round")
        for p in L + R: ov.add_patch(Circle(u(*p), .075 * s, fc=c, ec="none", zorder=7))
    else:
        ov.add_patch(Rectangle(u(.2, .2), .6 * s, .5 * s, fc="none", ec=c, lw=0.6, zorder=6))
        ov.add_patch(Rectangle(u(.2, .7), .3 * s, .13 * s, fc=c, ec="none", zorder=6))


def _icon_schedule(ov, x, yc, design, sc=2.4):

    k, c, g = {"sync": (1, .05, .016), "pipe": (3, .05, .016), "best": (3, .03, .018)}[design]
    c, g = c * sc, g * sc
    h, gap, free, gfree = 0.021, 0.005, [0.0] * k, 0.0
    for i in range(4):
        lane = int(np.argmin(free)); t0 = free[lane]
        gs = max(t0 + c, gfree); gfree = gs + g
        free[lane] = gfree if k == 1 else t0 + c
        yy = yc - h / 2 + (1 - lane) * (h + gap) if k > 1 else yc - h / 2
        ov.add_patch(Rectangle((x + t0, yy), c, h, fc="#6f6d66", ec="white", lw=0.3, zorder=6))
        ov.add_patch(Rectangle((x + gs, yy), g, h, fc=BLUE, ec="white", lw=0.3, zorder=6))


def fig_hostpath():
    from matplotlib.collections import LineCollection
    B = {m: json.load(open(f"{R}/breakdown_{m}.json")) for m in MODELS}
    st = [("decode", "Decode", "#6f6d66"), ("preprocess", "Resize, normalize", "#b9b7ae"),
          ("h2d_infer_sync", "Copy, infer, sync", BLUE), ("d2h_post_serialize", "Post-process", "#d4d2ca")]
    W, H = COL, 1.79
    fig = plt.figure(figsize=(W, H))
    ov = fig.add_axes([0, 0, 1, 1]); ov.set_xlim(0, W); ov.set_ylim(0, H); ov.axis("off"); ov.set_aspect("auto"); ov.set_autoscale_on(False)
    y0, y1 = 0.31, 1.44
    ax_in = lambda x0, x1: fig.add_axes([x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H])
    a1, a2 = ax_in(0.98, 1.93), ax_in(2.36, 3.46)
    for a in (a1, a2): a.set_ylim(-0.5, 5.5)
    yin = lambda r: y0 + (r + 0.5) / 6 * (y1 - y0)
    y = np.arange(len(MODELS))[::-1]
    for yi, m in zip(y, MODELS):
        s = B[m]["static"]; tot = sum(s[k] for k, *_ in st); left = 0
        for k, lab, col in st:
            w = s[k] / tot * 100
            a1.barh(yi, w, left=left, color=col, height=0.62, lw=0.5, edgecolor="white")
            left += w
        a1.text(102, yi, f"{s['total_mean']:.1f} ms", va="center", ha="left", fontsize=7, color=INK2, clip_on=False)
    a1.set_xlim(0, 100); a1.set_xticks([0, 50, 100]); a1.set_xlabel("Share of a synchronous request (%)")
    a1.set_yticks(y); a1.set_yticklabels([NICE[m] for m in MODELS]); a1.tick_params(axis="y", length=0)
    a1.spines["left"].set_visible(False)

    for r_hi, r_lo, lab, img, (w, h) in [(5, 3, "256$\\times$256", LEAF, (0.075, 0.075)),
                                         (2, 0, "1920 px", FRAME, (0.135, 0.101))]:
        top, bot = yin(r_hi) + 0.08, yin(r_lo) - 0.08
        ov.plot([0.235, 0.205, 0.205, 0.235], [top, top, bot, bot], color=MUTED, lw=0.6, solid_capstyle="butt")
        ix, iy = 0.12 - w / 2, top - 0.02 - h
        ov.imshow(_thumb_array(img, 160), extent=(ix, ix + w, iy, iy + h), zorder=5, interpolation="none", aspect="auto")
        ov.add_patch(Rectangle((ix, iy), w, h, fc="none", ec=INK2, lw=0.4, zorder=6))
        ov.text(0.12, (top - 0.03 - h + bot) / 2, lab, rotation=90, ha="center", va="center", fontsize=7, color=INK2)

    kinds = ["decode", "resize", "infer", "post"]; sz = 0.12
    for i, ((_, lab, col), kd) in enumerate(zip(st, kinds)):
        x, yy = (0.24, 1.20)[i // 2], (1.655, 1.495)[i % 2]
        _icon_stage(ov, kd, x, yy, sz, col)
        ov.text(x + sz + 0.04, yy + sz / 2, lab, ha="left", va="center", fontsize=7, color=INK)

    for yi, m in zip(y, MODELS):
        L = B[m]["ladder"]; v = [B[m]["static"]["serial_rps"], L["+graphs"]["rps"],
                                 max(L["+gpu-resize"]["rps"], L["+gpu-decode"]["rps"])]
        xs = np.geomspace(v[0], v[2], 40); pts = np.array([xs, np.full_like(xs, yi)]).T
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        cm = LinearSegmentedColormap.from_list("sb", ["#dedcd6", "#a9c8f0"])
        a2.add_collection(LineCollection(segs, colors=cm(np.linspace(0, 1, len(segs))), lw=2.6, capstyle="round", zorder=1))
        a2.scatter(v[0], yi, s=16, facecolor="white", edgecolor=MUTED, lw=0.9, zorder=3)
        a2.scatter(v[1], yi, s=13, marker="D", color=MUTED, lw=0, zorder=3)
        a2.scatter(v[2], yi, s=18, color=BLUE, lw=0, zorder=4)
        a2.text(v[2] * 1.3, yi, f"{v[2] / v[0]:.1f}$\\times$", va="center", ha="left", fontsize=7, color=INK2)
    a2.set_xscale("log"); a2.set_xlim(12, 3600); a2.set_xticks([20, 100, 1000]); a2.set_xticklabels(["20", "100", "1000"])
    a2.xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); a2.set_yticks([])
    a2.set_xlabel("Throughput (requests/s)"); a2.tick_params(axis="y", length=0); a2.spines["left"].set_visible(False)

    for yc, (lab, mk, design) in zip((1.725, 1.61, 1.495), [("Sync", "o", "sync"), ("+Pipe", "D", "pipe"), ("Best", "o", "best")]):
        kw = dict(marker=mk, ms=4 if mk == "o" else 3.3, ls="")
        if lab == "Sync": kw.update(mfc="white", mec=MUTED, mew=0.9)
        else: kw.update(color=MUTED if lab == "+Pipe" else BLUE, mew=0)
        ov.plot([2.40], [yc], **kw)
        ov.text(2.45, yc, lab, ha="left", va="center", fontsize=7, color=INK)
        _icon_schedule(ov, 2.78, yc, design)
    fig.savefig(os.path.join(F, "fig_hostpath.pdf"))
    plt.close(fig)


BE = ("gpu1", "be_lo", "be_hi")


def _load(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def reversal_table():

    srcs = [("gpu1", "maxn", ("charac2", "charac3")), ("be_lo", "maxn", ("charac6",)), ("be_hi", "maxn", ("charac6",)),
            ("lat_gpu", "maxn", ("charac2", "charac3")), ("lat_h1", "maxn", ("charac4",)), ("lat_h2", "maxn", ("charac4",)),
            ("lat_h3", "maxn", ("charac5",)), ("lat_h4", "maxn", ("charac5",)),
            ("gpu1", "15W", ("charac_pm15W",)), ("lat_gpu", "15W", ("charac_pm15W",)),
            ("gpu1", "15Wrs", ("charac_pm15Wrs",)), ("lat_gpu", "15Wrs", ("charac_pm15Wrs",))]
    out = {}
    for cond, clock, files in srcs:
        for m in MODELS:
            rows = sum((_load(f"{R}/{f}_{m}.jsonl") for f in files), [])
            alone = {r["cond"]: r for r in rows if r["cfg"] == "alone"}
            cells = collections.defaultdict(list)
            for r in rows:
                if r["cfg"] != "alone" and r["cond"] == cond: cells[r["load"]].append(r)
            for L, rs in cells.items():
                best = min(r["miss"] for r in rs); ok = [r for r in rs if r["miss"] <= best + 0.005 and r["miss"] <= 0.02]
                v = {}
                for p in ("gpur", "gpud"):
                    q = [r for r in ok if r["cfg"].startswith(p + "-")]
                    if cond in BE:
                        xs = [r["ct_gpu_rate"] / alone[cond]["ct_gpu_rate"] for r in q if r.get("ct_gpu_rate")]; v[p] = max(xs) if xs else None
                    else:
                        xs = [r["ct_p99"] for r in q if r.get("ct_p99") is not None]; v[p] = min(xs) if xs else None
                out[(cond, clock, m, L)] = v
    return out


def fig_reversal():
    T = reversal_table()
    rows = [("gpu1", "maxn"), ("be_lo", "maxn"), ("be_hi", "maxn"), ("lat_gpu", "maxn"), ("lat_h1", "maxn"),
            ("lat_h2", "maxn"), ("lat_h3", "maxn"), ("lat_h4", "maxn"),
            ("gpu1", "15W"), ("lat_gpu", "15W"), ("gpu1", "15Wrs"), ("lat_gpu", "15Wrs")]

    desc = {"gpu1": "YOLOv8n, back to back", "be_lo": "YOLOv8n, 25% of each second", "be_hi": "YOLOv8n, 45% of each second",
            "lat_gpu": "YOLOv8n, 60 Hz", "lat_h1": "YOLO11n-seg, 30 Hz", "lat_h2": "EfficientNet-L0, 100 Hz",
            "lat_h3": "YOLO11s, 40 Hz", "lat_h4": "YOLO11s, 60 Hz"}
    clk = {"15W": "original loads", "15Wrs": "rescaled loads"}
    loads = (0.35, 0.6, 0.8)
    gx, gy, cw, ch = 0.3, 0.5, 1.0, 1.0
    xs = {(m, L): i * (3 * cw + gx) + j * cw for i, m in enumerate(MODELS) for j, L in enumerate(loads)}
    ygroups = [0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2]
    ys = [-(k * ch + ygroups[k] * gy) for k in range(len(rows))]
    reds = ["#a8322f", "#d0605d", "#eab2b0"]; blues = ["#c3d9f5", "#5598e7", "#1c5cab"]
    cmap = LinearSegmentedColormap.from_list("div", reds + ["#f0efec"] + blues)
    lim = 25.0; W = xs[(MODELS[-1], 0.8)] + cw; XL = -10.6
    fig = plt.figure(figsize=(TXT, 2.5))
    ax = fig.add_axes([0.0, 0.16, 1.0, 0.72]); ax.set_xlim(XL, W + 0.05); ax.set_ylim(ys[-1] - 0.05, ch + 0.05); ax.axis("off")
    pad = dict(x=0.05, y=0.07)
    def box(x0, y0, **kw):
        ax.add_patch(Rectangle((x0 + pad["x"], y0 + pad["y"]), cw - 2 * pad["x"], ch - 2 * pad["y"], **kw))
    for k, (cond, clock) in enumerate(rows):
        y0 = ys[k]
        for m in MODELS:
            for L in loads:
                x0 = xs[(m, L)]; v = T.get((cond, clock, m, L))
                if v is None:
                    box(x0, y0, fc="#fafaf8", ec="none"); continue
                r, d = v["gpur"], v["gpud"]
                if r is not None and d is not None:
                    val = (d / r - 1) * 100 if cond in BE else (r / d - 1) * 100
                    box(x0, y0, fc=cmap(0.5 + 0.5 * np.clip(val / lim, -1, 1)) if abs(val) >= 1 else "#f0efec", ec="none")
                    s = "0" if abs(val) < 1 else f"{val:+.0f}".replace("-", "−")
                    ax.text(x0 + cw / 2, y0 + ch / 2, s, ha="center", va="center", fontsize=7,
                            color="white" if abs(val) > 14 else INK)
                else:
                    box(x0, y0, fc="white", ec="#c3c2b7", lw=0.5)
                    s = "r" if r is not None else ("d" if d is not None else "–")
                    col = reds[0] if r is not None else (blues[2] if d is not None else MUTED)
                    ax.text(x0 + cw / 2, y0 + ch / 2, sf(s), ha="center", va="center", fontsize=7, color=col)
        lab = desc[cond] if clock == "maxn" else desc[cond].split(", ")[1] + ", " + clk[clock]
        ax.text(-0.25, y0 + ch / 2, lab, ha="right", va="center", fontsize=7)
    for g, lab in ((0, "Best-effort\n(FP32):\nthroughput"), (1, "Periodic\n(FP16):\np99"),
                   (2, "15 W limits\n(YOLOv8n)")):
        ks = [k for k in range(len(rows)) if ygroups[k] == g]; y1, y2 = ys[ks[-1]] + 0.1, ys[ks[0]] + ch - 0.1
        ax.text(XL + 0.15, (y1 + y2) / 2 - (0.45 if g == 2 else 0), lab, ha="left", va="center", fontsize=7,
                fontweight="bold", linespacing=1.1)
        if g == 2: glyph(ax, g_bolt, (XL + 0.15, (y1 + y2) / 2 + 0.75), 6, 9, align=(0, 0.5))
        ax.plot([-7.55, -7.55], [y1, y2], color=MUTED, lw=0.6)

    for k, (cond, clock) in enumerate(rows):
        fn, kw = ((g_periodic, dict(hz=int(desc[cond].split(", ")[1].split()[0]))) if cond.startswith("lat")
                  else (g_besteffort, dict(duty={"be_lo": 0.25, "be_hi": 0.45}.get(cond))))
        glyph(ax, fn, (-7.0, ys[k] + ch / 2), 15, 6.5, **kw)
    from matplotlib.transforms import offset_copy
    for m in MODELS:
        img, tw = (LEAF, 6.4) if TASK[m] == "cls" else (FRAME, 8.5)
        x = xs[(m, 0.6)] + cw / 2; off = (tw + 2.2) / 2
        ax.text(x, ch + 0.95, NICE[m], ha="center", va="bottom", fontsize=7,
                transform=offset_copy(ax.transData, fig=fig, x=off, units="points"))
        thumb(ax, img, (x, ch + 0.95), 6.4, dx=off - text_w(NICE[m], 7) / 2 - 2.2, dy=0.4, align=(1, 0))
        for L in loads:
            ax.text(xs[(m, L)] + cw / 2, ch + 0.15, f"{L:g}", ha="center", va="bottom", fontsize=7, color=INK2)
    ax.text(-0.25, ch + 0.15, "Load", ha="right", va="bottom", fontsize=7, color=INK2)

    x0 = (0 - XL) / (W + 0.05 - XL); x1 = 1.0
    cx = x0 + 0.33 * (x1 - x0); cwid = 0.2
    cax = fig.add_axes([cx, 0.099, cwid, 0.035])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(-lim, lim), cmap), cax=cax,
                      orientation="horizontal", extend="both", extendfrac=0.06)
    cb.set_ticks([-20, -10, 0, 10, 20]); cb.set_ticklabels(["−20%", "−10", "0", "+10", "+20%"], fontsize=7)
    cax.tick_params(length=1.5, pad=1); cb.outline.set_visible(False)
    lr, lb = "GPU resizing more considerate", "GPU decoding more considerate"
    fig.text(cx - 0.008, 0.116, lr, fontsize=7, color=reds[0], va="center", ha="right")
    fig.text(cx + cwid + 0.008, 0.116, lb, fontsize=7, color=blues[2], va="center", ha="left")
    glyph(ax, g_tile, (cx - 0.008, 0.116), 8, 8, xycoords="figure fraction", dx=-text_w(lr, 7) - 3, align=(1, 0.5),
          kind="resize", fc=reds[0])
    glyph(ax, g_tile, (cx + cwid + 0.008, 0.116), 8, 8, xycoords="figure fraction", dx=text_w(lb, 7) + 3,
          align=(0, 0.5), kind="decode", fc=blues[2])
    from matplotlib.offsetbox import HPacker, TextArea
    def cell(letter, fc, ec, col):
        da = DrawingArea(10, 7.5, 0, 0)
        da.add_artist(Rectangle((0.5, 0.3), 9, 6.9, fc=fc, ec=ec, lw=0.5))
        if letter: da.add_artist(matplotlib.text.Text(5, 3.6, letter, ha="center", va="center", fontsize=7, color=col,
                                                      fontfamily="Liberation Sans" if letter in "rd" else "STIXGeneral"))
        return da
    T_ = lambda t: TextArea(t, textprops=dict(fontsize=7, color=INK))
    key = HPacker(children=[cell("r", "white", "#c3c2b7", reds[0]), T_("only " + sf("gpur") + " feasible,"),
                            cell("d", "white", "#c3c2b7", blues[2]), T_("only " + sf("gpud") + ","), cell("–", "white", "#c3c2b7", MUTED),
                            T_("neither,"), cell("", "#fafaf8", "none", INK), T_("not measured,"), cell("0", "#f0efec", "none", INK),
                            T_("within 1%")], align="center", pad=0, sep=2.5)
    ax.add_artist(AnnotationBbox(key, (cx + cwid / 2, 0.0), xycoords="figure fraction", box_alignment=(0.5, 0), frameon=False,
                                 pad=0, annotation_clip=False))
    save(fig, "fig_reversal", width=TXT)


def _release_times(tr):
    b = dict(tr["bounds"]); phs = sorted(int(k) for k in tr["ct_lat"]); out = {}
    for ph, cr in zip(phs, tr["ct_rel"]):
        lat = np.array([np.nan if x is None else x for x in tr["ct_lat"][str(ph)]["lat_ms"]])
        out[ph] = dict(t=b[ph] + np.array(cr["rel"]), lat=lat)
    return out


def _gpu_stages(tr):

    recs = [r for r in tr["records"] if not r["dropped"] and "pre" in r["stages"] and "gpu" in r["stages"]]
    a = lambda r, k: r["arrive"] + r["stages"][k]
    g0 = np.array([a(r, "pre") for r in recs]); g1 = np.array([a(r, "gpu") for r in recs])
    w0 = np.array([a(r, "gate0") if r["cfg"].endswith("-y") and "gate0" in r["stages"] else np.nan for r in recs])
    w1 = np.array([a(r, "gate") if r["cfg"].endswith("-y") else np.nan for r in recs])
    o = np.argsort(g0); return g0[o], g1[o], w0[o], w1[o]


def fig_trace(model="yolo11n", seed=26, ph=1, cond="lat_h1", win=0.200, at=7.5):
    arms = [("announced2", "Without yielding (" + sf("announced2") + ", " + sf("gpud") + ")"),
            ("announced2-yield", "With yielding (" + sf("announced2-yield") + ", " + sf("gpur") + ")")]
    fig = plt.figure(figsize=(COL, 2.1))
    gs = fig.add_gridspec(2, 2, width_ratios=[2.3, 1], hspace=0.62, wspace=0.4, left=0.19, right=0.99, top=0.8, bottom=0.15)
    axc = fig.add_subplot(gs[:, 1])
    for k, (rt, lab) in enumerate(arms):
        tr = json.load(gzip.open(f"{C}/traces_yield3/{model}_{rt}_s{seed}.json.gz"))
        rel = _release_times(tr)[ph]; alone = tr["alone"][cond]; b = dict(tr["bounds"])
        g0, g1, w0, w1 = _gpu_stages(tr)
        i0 = int(np.searchsorted(rel["t"], b[ph] + at)); t0 = rel["t"][i0] - 0.004
        ax = fig.add_subplot(gs[k, 0]); J = alone["ct_p50"]
        for t, l in zip(rel["t"], rel["lat"]):
            if t > t0 + win or t < t0 - 5e-4 or not np.isfinite(l): continue
            x = (t - t0) * 1e3
            ax.add_patch(Rectangle((x, 0.6), l, 0.32, fc=ORANGE, ec="none", alpha=0.9))
            ax.add_patch(Rectangle((x, 0.6), J, 0.32, fc="none", ec=INK, lw=0.5, ls=(0, (1.2, 1))))
            ax.text(x + max(l, J) + 0.8, 0.76, f"{l:.1f}", fontsize=6.5, va="center", ha="left", color=INK2)
        sel = (g1 > t0) & (g0 < t0 + win); lanes = []
        for a, e, u, v in zip(g0[sel], g1[sel], w0[sel], w1[sel]):
            j = next((i for i, last in enumerate(lanes) if last <= min(a, u if np.isfinite(u) else a)), None)
            if j is None: lanes.append(e); j = len(lanes) - 1
            else: lanes[j] = e
            yb = 0.06 + 0.17 * min(j, 2)
            if np.isfinite(u) and v - u > 3e-4:
                ax.add_patch(Rectangle(((u - t0) * 1e3, yb + 0.03), (v - u) * 1e3, 0.08, fc="none", ec=BLUE, lw=0.4, hatch="//////"))
            ax.add_patch(Rectangle(((a - t0) * 1e3, yb), (e - a) * 1e3, 0.14, fc=BLUE, ec="white", lw=0.3))
        ax.set_xlim(0, win * 1e3); ax.set_ylim(0, 1); ax.set_yticks([0.23, 0.76]); ax.set_yticklabels(["Service", "Neighbour"], fontsize=6.8)
        ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
        ax.set_title(lab, fontsize=7, loc="left", pad=1.5).set_x(-0.24)
        tf = ax.get_yaxis_transform()
        glyph(ax, g_periodic, (0, 0.76), 9, 6, xycoords=tf, dx=-text_w("Neighbour", 6.8) - 4, align=(1, 0.5), n=3)
        thumb(ax, FRAME, (0, 0.23), 6, xycoords=tf, dx=-text_w("Service", 6.8) - 4, align=(1, 0.5))
        if k == 1: glyph(ax, g_gate, (-0.24, 1), 3, 7.5, xycoords="axes fraction", dx=-2.5, dy=2.2, align=(1, 0))
        if k == 1: ax.set_xlabel("Time (ms)", labelpad=1)
        else: ax.set_xticklabels([])
    for rt, col, lab in (("announced2", MUTED, "without yielding"), ("announced2-yield", BLUE, "with yielding")):
        xs = []
        for s in range(26, 31):
            tr = json.load(gzip.open(f"{C}/traces_yield3/{model}_{rt}_s{s}.json.gz"))
            l = _release_times(tr)[ph]["lat"]; xs.append(l[np.isfinite(l)] / tr["alone"][cond]["ct_p99"])
        x = np.sort(np.concatenate(xs)); y = 1 - np.arange(len(x)) / len(x)
        axc.plot(x, y, color=col, lw=1.2, label=lab)
        q = np.percentile(x, 99); axc.plot([q], [0.01], marker="o", ms=3, color=col)
    axc.set_yscale("log"); axc.set_ylim(5e-4, 1.3); axc.set_xlim(0.8, 3.0); axc.set_xticks([1, 2, 3])
    axc.axhline(0.01, color=GRID, lw=0.6, zorder=0); axc.text(2.95, 0.0125, "p99", fontsize=6, ha="right", va="bottom", color=INK2)
    axc.set_xlabel("Latency / p99 alone", labelpad=1); axc.set_ylabel("Share of jobs above", labelpad=1)
    axc.set_yticks([1e-3, 1e-2, 1e-1, 1]); axc.set_yticklabels(["0.1%", "1%", "10%", "100%"])
    axc.text(1.97, 0.3, "without\nyielding", fontsize=6.4, color=INK2, ha="left", va="center", linespacing=1.0)
    axc.text(0.88, 1.3e-3, "with\nyielding", fontsize=6.4, color=BLUE, ha="left", va="bottom", linespacing=1.0)
    axc.set_title("Neighbour, whole phase", fontsize=7, loc="left", pad=1.5)
    hs = [Patch(color=ORANGE, label="neighbour job (ms)"), Patch(fc="none", ec=INK, ls=(0, (1.2, 1)), lw=0.6, label="median alone"),
          Patch(color=BLUE, label="service GPU interval"), Patch(fc="none", ec=BLUE, hatch="//////", lw=0.4, label="wait at gate")]
    fig.legend(handles=hs, ncol=4, loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=6.4, handlelength=1.1,
               columnspacing=0.8, handletextpad=0.3)
    save(fig, "fig_trace", width=COL)


ARMNAME = {"typed": "no yielding", "oracle": "oracle", "yield": "first gate", "predict": "predictive only",
           "react": "reactive only", "predict-shift": "shifted windows", "yield2": "revised gate", "aimd": "rate limit",
           "mps-eq": "MPS, equal", "mps-low": "MPS, low"}


def fig_cells():
    S1 = json.load(open(f"{R}/yield_cells_summary.json")); S2 = json.load(open(f"{R}/yield6_summary.json"))
    tests = [("Cell test 1", S1, ["typed", "oracle", "yield", "predict", "react", "predict-shift"]),
             ("Cell test 2", S2, ["typed", "oracle", "yield", "yield2", "aimd", "mps-eq", "mps-low"])]
    ours = {"yield", "yield2"}
    rows = []; y = 0.0
    for name, S, arms in tests:
        rows.append(("head", name, None, y)); y -= 0.95
        for a in arms:
            cs = [(k.split("|"), v) for k, v in S["cells"].items() if k.split("|")[3] == a]
            rows.append(("arm", a, (cs, S["per_arm"][a]), y)); y -= 1.0
        y -= 0.25
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL, 2.55), sharey=True, gridspec_kw=dict(width_ratios=[2.4, 1], wspace=0.24))
    rng = np.random.default_rng(7)
    for kind, a, d, yy in rows:
        if kind == "head":
            a1.text(0.03, yy, a, transform=a1.get_yaxis_transform(), fontsize=7, fontweight="bold", va="center")
            continue
        cs, pa = d
        if a in ours: a1.axhspan(yy - 0.5, yy + 0.5, color="#eef4fc", lw=0, zorder=0); a2.axhspan(yy - 0.5, yy + 0.5, color="#eef4fc", lw=0, zorder=0)
        for (m, ct, L, _), v in cs:
            t = TASK[m]
            a1.scatter(v["ct_p99"], yy + rng.uniform(-0.28, 0.28), s=10, marker=TMRK[t], color=TCOL[t], ec="white", lw=0.25,
                       alpha=0.85, zorder=2)
        mu = pa["ct_p99"]
        a1.plot([mu, mu], [yy - 0.42, yy + 0.42], color=INK, lw=1.4, zorder=3, solid_capstyle="butt")
        a1.text(1.025, yy, f"{mu:.2f}", transform=a1.get_yaxis_transform(), fontsize=7, va="center", ha="left", color=INK,
                fontweight="bold" if a in ours else "normal", clip_on=False)
        miss = pa["miss"] * 100
        a2.barh(yy, miss, height=0.6, color=BLUE if a in ours else "#b9b7ae", lw=0, zorder=2)
        a2.text(miss + 0.25, yy, f"{miss:.2f}", fontsize=7, va="center", ha="left", color=INK)
    ys = [r[3] for r in rows if r[0] == "arm"]; labs = [ARMNAME[r[1]] for r in rows if r[0] == "arm"]
    a1.set_yticks(ys); a1.set_yticklabels(labs, fontsize=7); a1.tick_params(axis="y", length=0)
    a1.set_ylim(min(ys) - 0.7, rows[0][3] + 0.6)
    a1.axvline(1, color=MUTED, lw=0.6, ls=(0, (2, 2)), zorder=1)
    a1.set_xscale("log"); a1.set_xlim(0.78, 7); a1.set_xticks([1, 1.5, 2, 3, 5]); a1.set_xticklabels(["1 (alone)", "1.5", "2", "3", "5"])
    a1.xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); a1.set_xlabel("Co-tenant p99 / alone, per cell (log)")
    a2.set_xlim(0, 11); a2.set_xticks([0, 4, 8]); a2.set_xlabel("Own miss (%)")
    for a in (a1, a2): a.spines["left"].set_visible(False); a.tick_params(axis="y", length=0)
    a1.text(1.025, rows[0][3], "Mean", transform=a1.get_yaxis_transform(), fontsize=7, va="center", ha="left", color=INK2)

    G = {"typed": (g_sliders, 10, dict()), "oracle": (g_sliders, 10, dict(c=MUTED)), "aimd": (g_sawtooth, 10, dict()),
         "mps-eq": (g_mps, 10, dict()), "mps-low": (g_mps, 10, dict(low=True))}
    lw_ = max(text_w(ARMNAME[r[1]], 7) for r in rows if r[0] == "arm") + 5
    for kind, a, d, yy in rows:
        if kind != "arm": continue
        fn, w, kw = G.get(a, (g_gate, 4, dict()))
        glyph(a1, fn, (0, yy), w, 7, xycoords=a1.get_yaxis_transform(), dx=-lw_ - 6, **kw)

    from matplotlib.offsetbox import HPacker, TextArea, PaddedBox
    def mark(t):
        da = DrawingArea(5, 6, 0, 0); da.add_artist(Line2D([2.5], [3], ls="", marker=TMRK[t], color=TCOL[t], ms=4.0)); return da
    def img(name):
        a = _thumb_array(name, 120)
        return PaddedBox(OffsetImage(a, zoom=6.5 / a.shape[0], interpolation="none"), pad=0, draw_frame=True,
                         patch_attrs=dict(lw=0.4, ec=INK2, fc="none"))
    T_ = lambda t: TextArea(t, textprops=dict(fontsize=7, color=INK))
    mean = DrawingArea(7, 6, 0, 0); mean.add_artist(Line2D([3.5, 3.5], [0, 6], color=INK, lw=1.4))
    items = []
    for t, name in (("det", FRAME), ("seg", FRAME), ("cls", LEAF)):
        items.append(HPacker(children=[img(name), mark(t), T_(TLAB[t])], align="center", pad=0, sep=1.5))
    items.append(HPacker(children=[mean, T_("mean")], align="center", pad=0, sep=1.5))
    leg = HPacker(children=items, align="center", pad=0, sep=6)
    a1.add_artist(AnnotationBbox(leg, (0, 1.0), xycoords="axes fraction", xybox=(-lw_ - 11, 4), boxcoords="offset points",
                                 box_alignment=(0, 0), frameon=False, pad=0, annotation_clip=False))
    save(fig, "fig_cells", width=COL)


LBLUE, NAVY = "#7fb0ec", "#16427e"
ARM = {"announced-yield": (LBLUE, (0, (3, 1.5)), "o"), "announced2-yield": (BLUE, "-", "o"),
       "announced2-yield-lead": (NAVY, "-", "s"), "announced2-yield2-lead": (NAVY, "-", "D")}
TL = [("Test 1", "traces_yield", [("announced", MUTED, "-"), ("announced-yield", LBLUE, "-")], [(3.0, LBLUE)]),
      ("Test 2", "traces_yield3", [("announced2", MUTED, "-"), ("announced-yield", LBLUE, "-"),
                                    ("announced2-yield", BLUE, "-")], [(3.10, LBLUE), (0.25, BLUE)]),
      ("Test 3", "traces_lead", [("announced2-lead", MUTED, "-"), ("announced2-yield", BLUE, "-"),
                                 ("announced2-yield-lead", NAVY, "-")], [(0.26, BLUE), (0.0, NAVY)]),
      ("Test 4", "traces_unseen", [("announced2-lead", MUTED, "-"), ("announced2-yield-lead", NAVY, "-")], [(0.0, NAVY)]),
      ("Test 5", "traces_y7", [("announced2-lead", MUTED, "-"), ("announced2-yield2-lead", NAVY, "-")], [(0.0, NAVY)])]
NB = 15
SUB = {"Test 1": "late switch", "Test 2": "early switch", "Test 3": "announced ahead",
       "Test 4": "unseen", "Test 5": "revised gate"}

TLNAME = {"announced": "no yielding", "announced2": "no yielding", "announced2-lead": "no yielding",
          "announced-yield": "late switch", "announced2-yield": "on announcement", "announced2-yield-lead": "announced ahead",
          "announced2-yield2-lead": "revised gate"}


Y7GROUPS = {"orig": ("mobilenetv3_small", "efficientnet_lite0", "deit_tiny", "yolov8n", "yolo11n"), "new": ("yolov8s", "yolo11s")}


def _bins(d, rt, models=None):

    out = []
    for f in sorted(glob.glob(f"{C}/{d}/*_{rt}_s*.json.gz")):
        if models and os.path.basename(f).split(f"_{rt}_s")[0] not in models: continue
        tr = json.load(gzip.open(f))
        if "ct_rel" in tr and tr["ct_rel"]:
            rel = _release_times(tr)
        else:
            rel = {}
            for k, v in tr["ct_lat"].items():
                hz = float(tr["phases"][int(k)]["gpulat"].split(":")[1])
                lat = np.array([np.nan if x is None else x for x in v["lat_ms"]]); rel[int(k)] = dict(t=np.arange(len(lat)) / hz, lat=lat)
        for ph, x in rel.items():
            P = tr["phases"][ph]
            a = tr["alone"][P["lat"]]["ct_p99"]; dt = x["t"] - x["t"][0]; row = []
            for i in range(NB):
                y = x["lat"][(dt >= i) & (dt < i + 1)]
                row.append(float(np.nanpercentile(y, 99) / a) if np.isfinite(y).sum() >= 5 else np.nan)
            out.append(row)
    return out


def timeline_bins():
    p = os.path.join(CACHE, "timeline_bins.json")
    D = json.load(open(p)) if os.path.exists(p) else {}
    if all(t in D for t, *_ in TL) and "Test 5 groups" in D: return D
    os.makedirs(CACHE, exist_ok=True)
    for t, d, arms, _ in TL:
        if t not in D: D[t] = {rt: _bins(d, rt) for rt, *_ in arms}
    if "Test 5 groups" not in D:
        D["Test 5 groups"] = {g: {rt: _bins("traces_y7", rt, ms) for rt, *_ in TL[-1][2]} for g, ms in Y7GROUPS.items()}
    json.dump(D, open(p, "w")); return D


def fig_timelines():
    D = timeline_bins(); nb = 13
    panels = [(p, None) for p in TL[:-1]] + [(TL[-1], g) for g in Y7GROUPS]
    fig, axs = plt.subplots(1, len(panels), figsize=(TXT, 2.0), sharey=True,
                            gridspec_kw=dict(wspace=0.08, width_ratios=[1] * (len(TL) - 1) + [0.66] * len(Y7GROUPS)))
    x = np.arange(nb) + 0.5
    top = 0
    for ax, ((t, d, arms, sw), g) in zip(axs, panels):
        delay = {rt: s for rt, (s, _) in zip([a[0] for a in arms[1:]], sw)}
        for k, (rt, col, _) in enumerate(arms):
            col, ls, mk = ARM.get(rt, (MUTED, "-", "o"))
            M = np.array(D["Test 5 groups"][g][rt] if g else D[t][rt], float)[:, :nb]; mu = np.nanmean(M, 0)
            rng = np.random.default_rng(1); bs = [np.nanmean(M[rng.integers(0, len(M), len(M))], 0) for _ in range(400)]
            lo, hi = np.percentile(bs, [2.5, 97.5], 0)
            if k in (0, len(arms) - 1):
                ax.fill_between(x, lo, hi, color=col, alpha=0.12, lw=0); top = max(top, np.nanmax(hi))
            lab = TLNAME[rt] + (", " + re.sub(r"\.$", ".0", f"{delay[rt]:.2f}".rstrip("0")) + " s" if delay.get(rt) else "")
            ax.plot(x, mu, color=col, ls=ls, lw=1.2, label=lab, marker=mk, ms={"o": 2.5, "D": 3.0}.get(mk, 2.3))
            if rt in delay:
                ax.axvline(delay[rt], color=col, lw=0.8, ls=(0, (1, 1.2)), zorder=1)
                nz = sum(1 for r2 in delay if r2 != rt and abs(delay[r2] - delay[rt]) < 0.6 and list(delay).index(r2) < list(delay).index(rt))
                glyph(ax, g_gate, (delay[rt], 1), 3, 7, xycoords=ax.get_xaxis_transform(), dx=1.5 + 4.5 * nz, dy=-1.5,
                      align=(0, 1), c=col)
        ax.set_xlim(0, nb); ax.set_xticks([0, 3, 6, 9, 12]); ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
        ax.set_yticks([1.25, 1.5, 1.75, 2.0, 2.25])
        if g:
            ax.text(0.97, 0.905, {"orig": "5 original models", "new": "2 new models"}[g], transform=ax.transAxes, fontsize=7,
                    ha="right", va="top", color=INK2)
        if g != "new":
            ax.set_title(f"{t}: {SUB[t]}", fontsize=7.2, loc="left", pad=1.5, fontweight="bold")
        ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.0), fontsize=7, handlelength=0.9, borderaxespad=0.1,
                  labelspacing=0.12, handletextpad=0.25, frameon=True, facecolor="white", edgecolor="none",
                  framealpha=0.9, borderpad=0.2)
    for ax in axs: ax.set_ylim(0.95, top + 0.02)
    axs[0].set_ylabel("Co-tenant p99 / alone\nin each 1-s bin")
    fig.supxlabel("Time since the co-tenant's first job (s)", fontsize=7.5, y=-0.06)
    save(fig, "fig_timelines", width=TXT)


def fig_heldout(model="yolov8n", seed=10, runtimes=("edgeadart", "edgeadart-typed", "oracle-polite"), tdir="traces_heldout"):

    cols = {"edgeadart": MUTED, "edgeadart-typed": AQUA, "oracle-polite": INK}
    fig, axes = plt.subplots(4, 1, figsize=(TXT, 3.0), sharex=True, gridspec_kw=dict(height_ratios=[1, 1, 0.85, 0.65], hspace=0.12))
    pl = {"cpu": 0, "cpus": 1, "gpur": 2, "gpud": 3}; tr0 = None
    for j, rt in enumerate(runtimes):
        tr = json.load(gzip.open(f"{C}/{tdir}/{model}_{rt}_s{seed}.json.gz", "rt")); tr0 = tr0 or tr
        t = np.array([r["arrive"] for r in tr["records"]])
        bad = np.array([r["dropped"] or r["lat"] > tr["slo"] for r in tr["records"]])
        edges = np.arange(0, tr["duration"], 1.0)
        miss = [bad[(t >= a) & (t < a + 1)].mean() * 100 if np.any((t >= a) & (t < a + 1)) else np.nan for a in edges]
        ls = (0, (3, 1.5)) if rt == "oracle-polite" else "-"; lw = 0.9
        axes[0].plot(edges + 0.5, miss, color=cols[rt], lw=lw, ls=ls, label=sf({"edgeadart": "kind-blind", "edgeadart-typed": "kind-aware"}.get(rt, rt)))
        starts = [b for p_, b in tr["bounds"] if p_ >= 0]; ends = starts[1:] + [tr["duration"]]
        for ph, v in tr["ct_lat"].items():
            P = tr["phases"][int(ph)]
            if not P.get("gpulat"): continue
            hz = float(P["gpulat"].split(":")[1]); lat = np.array([np.nan if x is None else x for x in v["lat_ms"]])
            d0 = ends[int(ph)] - starts[int(ph)] - (len(lat) - 0.5) / hz
            rel = starts[int(ph)] + d0 + np.arange(len(lat)) / hz; e = np.arange(starts[int(ph)] + d0, rel.max(), 1.0)
            p99 = [np.nanpercentile(lat[(rel >= a) & (rel < a + 1)], 99) if np.isfinite(lat[(rel >= a) & (rel < a + 1)]).any()
                   else np.nan for a in e]
            axes[1].plot(e + 0.5, p99, color=cols[rt], lw=lw, ls=ls)
        ts = np.array([c[0] for c in tr["ctl"]]); ks = [c[2] for c in tr["ctl"]]
        off = (j - (len(runtimes) - 1) / 2) * 0.14
        axes[2].step(ts, [pl[k.split("-")[0]] + off for k in ks], where="post", color=cols[rt], lw=lw, ls=ls)
        axes[3].step(ts, [int(k.split("-")[1][1:]) + off for k in ks], where="post", color=cols[rt], lw=lw, ls=ls)
    kind = lambda P: "periodic" if P.get("gpulat") else "best-effort" if P.get("gpu") else "cpu" if P.get("cpu") or P.get("cpulat") else None
    shade = {"periodic": "#fbece3", "best-effort": "#e9e8e3", "cpu": "#f5f5f2"}
    starts = [b for p_, b in tr0["bounds"] if p_ >= 0]; ends = starts[1:] + [tr0["duration"]]
    for (a, b), P in zip(zip(starts, ends), tr0["phases"]):
        k = kind(P)
        for ax in axes:
            if k: ax.axvspan(a, b, color=shade[k], lw=0, zorder=0)
            ax.axvline(a, color="#c3c2b7", lw=0.4, zorder=0)
        lab = (P.get("lat") or ("gpu1" if P.get("gpu") and not P.get("cpu") else "cpu4+gpu1" if P.get("gpu") else "cpu4" if P.get("cpu")
               else "lat_gpu" if P.get("gpulat") else "lat_cpu" if P.get("cpulat") else "none"))
        dual = bool(P.get("cpu") and P.get("gpu"))
        lab_sf = r"$\mathsf{cpu4{+}gpu1}$" if dual else sf(lab)
        xmid = (a + b) / 2
        if dual:

            tw = text_w(lab, 6.5, "Liberation Sans")
            axes[0].annotate(lab_sf, (xmid, 1.03), xycoords=axes[0].get_xaxis_transform(), xytext=(5.2, 0),
                             textcoords="offset points", fontsize=6.5, ha="center", va="bottom", color=INK2, annotation_clip=False)
            at = dict(xycoords=axes[0].get_xaxis_transform(), dx=5.2 - tw / 2 - 1.8, dy=0.3, align=(1, 0))
            glyph(axes[0], g_chip, (xmid, 1.03), 6.0, 6.0, **at)
            glyph(axes[0], g_besteffort, (xmid, 1.03), 6.5, 5.2, **dict(at, dx=at["dx"] - 6.8))
        else:
            axes[0].text(xmid, 1.03, lab_sf, transform=axes[0].get_xaxis_transform(), fontsize=6.5, ha="center", va="bottom", color=INK2)
            at = dict(xycoords=axes[0].get_xaxis_transform(), dx=-text_w(lab, 6.5, "Liberation Sans") / 2 - 2.5, dy=0.3, align=(1, 0))
            if k == "periodic": glyph(axes[0], g_periodic, (xmid, 1.03), 10, 5.5, hz=float(P["gpulat"].split(":")[1]), **at)
            elif k == "best-effort" and not P.get("cpu"): glyph(axes[0], g_besteffort, (xmid, 1.03), 10, 5.5, **at)
            elif k: glyph(axes[0], g_chip, (xmid, 1.03), 6.5, 6.5, **at)
    axes[0].set_ylabel("Own miss\n(%, 1-s bins)"); axes[1].set_ylabel("Co-tenant\np99 (ms)")
    axes[2].set_yticks(range(4)); axes[2].set_yticklabels([sf(k) for k in pl]); axes[2].set_ylim(-0.5, 3.5); axes[2].set_ylabel("Placement")
    axes[3].set_yticks([1, 3, 5]); axes[3].set_ylim(0.5, 5.5); axes[3].set_ylabel("Workers"); axes[3].set_xlabel("Time (s)")
    for ax in axes: ax.yaxis.set_label_coords(-0.058, 0.5)
    axes[0].legend(ncol=len(runtimes), fontsize=6.8, loc="upper right", bbox_to_anchor=(1, 1.0), handlelength=1.8)
    axes[3].set_xlim(0, tr0["duration"])
    save(fig, f"timeline_heldout_{model}_s{seed}", width=TXT)


FIGS = dict(heldout=fig_heldout, hostpath=fig_hostpath, reversal=fig_reversal, trace=fig_trace, cells=fig_cells, timelines=fig_timelines)
if __name__ == "__main__":
    for n in sys.argv[1:] or FIGS:
        FIGS[n](); print("wrote", n)
