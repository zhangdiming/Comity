import collections, glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(__file__), "results"); F = os.path.join(os.path.dirname(__file__), "..", "figures")
plt.rcParams.update({"font.size": 7, "font.family": "sans-serif", "axes.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42})
PCOL = {"cpu": "#8c8c8c", "gpur": "#4c78a8", "gpud": "#f58518"}
COND = ["nominal", "cpu4", "gpu1", "cpu4gpu1", "mem3"]
CLAB = {"nominal": "none", "cpu4": "CPU", "gpu1": "GPU", "cpu4gpu1": "CPU+GPU", "mem3": "memory"}
NICE = {"yolo11n": "YOLO11n", "yolov8n": "YOLOv8n", "mobilenetv3_small": "MobileNetV3-S", "efficientnet_lite0": "EffNet-Lite0",
        "yolo11n_seg": "YOLO11n-seg", "deit_tiny": "DeiT-Tiny"}


def charac(model):
    rows = [json.loads(l) for l in open(f"{R}/charac_{model}.jsonl")]
    cells = collections.defaultdict(dict)
    for r in rows: cells[(r["cond"], r["rate"])][r["cfg"]] = r
    return rows, cells


def fig_charac(model="yolo11n", out="charac_yolo11n.pdf"):

    rows, cells = charac(model); rates = sorted({r["rate"] for r in rows})
    fig, axes = plt.subplots(1, len(COND), figsize=(7.1, 1.75), sharey=True)
    for ax, cond in zip(axes, COND):
        x = np.arange(len(rates)); w = 0.26
        for j, p in enumerate(["cpu", "gpur", "gpud"]):
            best = [min((c for c in cells[(cond, rt)].values() if c["placement"] == p), key=lambda c: (c["miss"], c["p95"] or 1e9))
                    for rt in rates]
            ax.bar(x + (j - 1) * w, [b["miss"] * 100 for b in best], w, color=PCOL[p], label=p if cond == "nominal" else None)
            for xi, b in zip(x, best):
                ax.text(xi + (j - 1) * w, b["miss"] * 100 + 1.5, str(b["workers"]), ha="center", fontsize=4.5, color="#333")
        ax.set_xticks(x); ax.set_xticklabels([f"{int(r)}" for r in rates]); ax.set_title(f"interference: {CLAB[cond]}", fontsize=7)
        ax.set_xlabel("arrival rate (req/s)"); ax.set_ylim(0, 105)
    axes[0].set_ylabel("SLO miss rate (%)"); axes[0].legend(loc="upper left", fontsize=6, handlelength=1)
    fig.tight_layout(pad=0.3, w_pad=0.6); fig.savefig(f"{F}/{out}"); plt.close(fig)


def fig_breakdown(models=("mobilenetv3_small", "efficientnet_lite0", "yolov8n", "yolo11n"), out="breakdown.pdf"):
    B = {m: json.load(open(f"{R}/breakdown_{m}.json")) for m in models if os.path.exists(f"{R}/breakdown_{m}.json")}
    if not B: return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.1, 1.9), gridspec_kw=dict(width_ratios=[1, 1.25]))
    st = [("decode", "JPEG decode", "#bab0ac"), ("preprocess", "resize+normalize", "#9d755d"),
          ("h2d_infer_sync", "H2D+enqueue+GPU", "#4c78a8"), ("d2h_post_serialize", "D2H+post+serialize", "#54a24b")]
    y = np.arange(len(B))
    left = np.zeros(len(B))
    for k, lab, col in st:
        v = np.array([B[m]["static"][k] for m in B]); a1.barh(y, v, left=left, color=col, label=lab, height=0.6); left += v
    a1.set_yticks(y); a1.set_yticklabels([NICE[m] for m in B]); a1.invert_yaxis(); a1.set_xlabel("static runtime latency (ms)")
    a1.legend(fontsize=5.5, loc="lower right", ncol=1)
    steps = ["static", "pipelined", "+graphs", "+gpu-resize", "+gpu-decode"]
    x = np.arange(len(steps)); w = 0.8 / len(B)
    for i, m in enumerate(B):
        v = [B[m]["static"]["serial_rps"]] + [B[m]["ladder"][s]["rps"] for s in steps[1:]]
        a2.bar(x + (i - (len(B) - 1) / 2) * w, v, w, label=NICE[m])
    a2.set_xticks(x); a2.set_xticklabels(steps); a2.set_ylabel("saturation throughput (req/s)"); a2.set_yscale("log")
    a2.legend(fontsize=5.5, ncol=2)
    fig.tight_layout(pad=0.3); fig.savefig(f"{F}/{out}"); plt.close(fig)


def fig_timeline(trace, out="timeline_yolo11n.pdf", runtimes=("async-nom", "edgeadart"), tdir=None):
    import gzip
    fig, axes = plt.subplots(3, 1, figsize=(7.1, 2.9), sharex=True, gridspec_kw=dict(height_ratios=[1.2, 1, 0.8]))
    cols = {"static": "#8c8c8c", "async-nom": "#4c78a8", "async-best": "#72b7b2", "oracle": "#b279a2", "edgeadart": "#e45756",
            "learned": "#54a24b"}
    tr0 = None
    for rt in runtimes:
        tr = json.load(gzip.open(f"{tdir}/{trace}_{rt}_s1.json.gz", "rt")); tr0 = tr0 or tr
        recs = [r for r in tr["records"]]; t = np.array([r["arrive"] for r in recs]); lat = np.array([r["lat"] * 1e3 for r in recs])
        dropped = np.array([r["dropped"] for r in recs])

        edges = np.arange(t.min(), t.max(), 1.0)
        p95 = [np.percentile(lat[(t >= a) & (t < a + 1) & ~dropped], 95) if np.any((t >= a) & (t < a + 1) & ~dropped) else np.nan for a in edges]
        miss = [np.mean((lat[(t >= a) & (t < a + 1)] > tr["slo"] * 1e3) | dropped[(t >= a) & (t < a + 1)]) * 100
                if np.any((t >= a) & (t < a + 1)) else np.nan for a in edges]
        axes[0].plot(edges, p95, color=cols[rt], lw=0.8, label=rt); axes[1].plot(edges, miss, color=cols[rt], lw=0.8)
        if rt == "edgeadart":
            pl = {"cpu": 0, "gpur": 1, "gpud": 2}
            cfgs = [(c[0], c[2]) for c in tr["ctl"]]
            ts = np.array([c[0] for c in cfgs]); ks = [c[1] for c in cfgs]
            axes[2].step(ts, [pl.get(k.split("-")[0], np.nan) + 0.08 * (int(k.split("-")[1][1:]) - 3) for k in ks],
                         where="post", color=cols[rt], lw=0.8)
    axes[0].axhline(tr0["slo"] * 1e3, color="k", lw=0.5, ls=":"); axes[0].set_ylabel("p95 (ms)"); axes[0].legend(ncol=len(runtimes), fontsize=6)
    axes[1].set_ylabel("miss (%)"); axes[2].set_yticks([0, 1, 2]); axes[2].set_yticklabels(["cpu", "gpur", "gpud"])
    axes[2].set_ylabel("EdgeAdaRT\nplacement"); axes[2].set_xlabel("time (s)")
    for ax in axes:
        for (ph, b) in tr0["bounds"][1:]:
            ax.axvline(b, color="#ccc", lw=0.4)
    for (ph, b), p in zip(tr0["bounds"][1:], tr0["phases"]):
        lab = "+".join(k for k in ("cpu", "gpu", "mem") if p.get(k)) or "-"
        axes[0].text(b + 0.5, axes[0].get_ylim()[1] * 0.92, f"{lab}\n{p['rate']:.0f}/s", fontsize=4.5, va="top")
    fig.tight_layout(pad=0.3, h_pad=0.2); fig.savefig(f"{F}/{out}"); plt.close(fig)


def fig_power(models=("mobilenetv3_small", "efficientnet_lite0", "deit_tiny", "yolov8n", "yolo11n", "yolo11n_seg"),
              out="power_charac.pdf"):

    P = json.load(open(f"{R}/platform_charac.json")); ms = [m for m in models if m in P]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.1, 1.8))
    x = np.arange(len(COND)); w = 0.8 / len(ms)
    for i, m in enumerate(ms):
        pw = [np.mean([P[m][c][p]["power_mean"] for p in P[m][c]]) for c in COND]
        tj = [np.mean([P[m][c][p]["temp_mean"] for p in P[m][c]]) for c in COND]
        a1.bar(x + (i - (len(ms) - 1) / 2) * w, pw, w, label=NICE[m]); a2.bar(x + (i - (len(ms) - 1) / 2) * w, tj, w)
    for a, lab in ((a1, "board input power (W)"), (a2, "junction temp. (°C)")):
        a.set_xticks(x); a.set_xticklabels([CLAB[c] for c in COND]); a.set_ylabel(lab); a.set_xlabel("interference")
    a2.set_ylim(50, None); fig.legend(*a1.get_legend_handles_labels(), loc="upper center", ncol=len(ms), fontsize=6)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.9)); fig.savefig(f"{F}/{out}"); plt.close(fig)


def fig_thermal(model="yolo11n", out=None):

    import gzip
    p = os.path.join(os.path.dirname(__file__), "traces", f"thermal_{model}.json.gz")
    if not os.path.exists(p): return
    tr = json.load(gzip.open(p, "rt")); segs = []; off = 0.0
    for name in ("idle_pre", "soak", "soak_intf", "idle_post"):
        tel = tr[name] if isinstance(tr[name], list) else tr[name]["telemetry"]
        t0 = tel[0]["t"]; segs.append((name, off, tel, tr[name].get("records") if isinstance(tr[name], dict) else None, t0))
        off += tel[-1]["t"] - t0
    fig, axes = plt.subplots(4, 1, figsize=(7.1, 3.6), sharex=True)
    for name, o, tel, recs, t0 in segs:
        t = np.array([s["t"] - t0 for s in tel]) + o
        sm = lambda k: np.convolve([s.get(k) or 0 for s in tel], np.ones(50) / 50, "same")
        axes[0].plot(t / 60, [s["temp_c"] for s in tel], color="#e45756", lw=0.6)
        axes[0].plot(t / 60, [s.get("temp_gpu") or np.nan for s in tel], color="#f58518", lw=0.4)
        axes[1].plot(t / 60, sm("power_w"), color="#4c78a8", lw=0.6); axes[1].plot(t / 60, sm("p_cpu_gpu_cv_w"), color="#72b7b2", lw=0.5)
        ax2 = axes[2]; ax2.plot(t / 60, [s.get("fan_rpm") or np.nan for s in tel], color="#54a24b", lw=0.6)
        if recs:
            a = np.array([r["arrive"] for r in recs]); l = np.array([r["lat"] * 1e3 for r in recs]); d = np.array([r["dropped"] for r in recs])
            e = np.arange(a.min(), a.max(), 10.0)
            p50 = [np.median(l[(a >= x) & (a < x + 10) & ~d]) if np.any((a >= x) & (a < x + 10) & ~d) else np.nan for x in e]
            p95 = [np.percentile(l[(a >= x) & (a < x + 10) & ~d], 95) if np.any((a >= x) & (a < x + 10) & ~d) else np.nan for x in e]
            tb = tel[0]["t"]; axes[3].plot((e - tb + o) / 60, p50, color="#b279a2", lw=0.6, label="p50" if name == "soak" else None)
            axes[3].plot((e - tb + o) / 60, p95, color="#9d755d", lw=0.6, label="p95" if name == "soak" else None)
        for ax in axes: ax.axvline(o / 60, color="#ccc", lw=0.4)
        axes[0].text(o / 60 + 0.3, 1.0, name.replace("_", "-"), transform=axes[0].get_xaxis_transform(), fontsize=5, va="top")
    axes[0].set_ylabel("temp. (°C)\ntj / gpu"); axes[1].set_ylabel("power (W)\nin / cpu+gpu"); axes[2].set_ylabel("fan (rpm)")
    axes[3].set_ylabel("latency (ms)"); axes[3].legend(fontsize=5); axes[3].set_xlabel("time (min)")
    fig.tight_layout(pad=0.3, h_pad=0.2); fig.savefig(f"{F}/{out or f'thermal_{model}.pdf'}"); plt.close(fig)


TASK = {"mobilenetv3_small": "cls", "efficientnet_lite0": "cls", "deit_tiny": "cls", "yolov8n": "det", "yolo11n": "det",
        "yolo11n_seg": "seg"}
TCOL = {"cls": "#2a78d6", "det": "#eb6834", "seg": "#1baf7a"}
TMRK = {"cls": "o", "det": "s", "seg": "^"}


def reversal_cells(models=tuple(TASK)):

    out = []
    for m in models:
        rows = [json.loads(l) for f in (f"{R}/charac2_{m}.jsonl", f"{R}/charac3_{m}.jsonl", f"{R}/charac4_{m}.jsonl")
                if os.path.exists(f) for l in open(f)]
        alone = {r["cond"]: r for r in rows if r["cfg"] == "alone"}
        cells = collections.defaultdict(list)
        for r in rows:
            if r["cfg"] != "alone" and r["cond"] in ("gpu1", "lat_gpu", "lat_h1", "lat_h2"): cells[(r["cond"], r["load"])].append(r)
        for (c, L), rs in sorted(cells.items()):
            best = min(r["miss"] for r in rs); ok = [r for r in rs if r["miss"] <= best + 0.005 and r["miss"] <= 0.02]
            v = {}
            for p in ("gpur", "gpud"):
                q = [r for r in ok if r["cfg"].startswith(p + "-")]
                if not q: v[p] = None
                elif c == "gpu1": v[p] = max(r["ct_gpu_rate"] / alone[c]["ct_gpu_rate"] for r in q)
                else: v[p] = min(r["ct_p99"] for r in q if r.get("ct_p99") is not None)
            out.append(dict(model=m, cond=c, load=L, **v))
    return out


def fig_reversal(out="reversal.pdf"):

    cs = reversal_cells(); conds = ["gpu1", "lat_gpu", "lat_h1", "lat_h2"]
    lab = ["best-effort\n(gpu1)", "periodic\n(lat_gpu)", "held-out\nperiodic (lat_h1)", "held-out\nperiodic (lat_h2)"]
    fig, ax = plt.subplots(figsize=(3.45, 1.95))
    ax.axhspan(-1, 1, color="#e6e5e1", lw=0, zorder=0)
    ax.axhline(0, color="#8c8b87", lw=0.6, zorder=1)
    rng = np.random.default_rng(3); lo = -37
    for i, c in enumerate(conds):
        n_inf = 0
        for r in (r for r in cs if r["cond"] == c):
            if r["gpur"] is None and r["gpud"] is None: continue
            t = TASK[r["model"]]; x = i + rng.uniform(-0.22, 0.22)
            if r["gpud"] is None:
                ax.scatter(i - 0.24 + 0.12 * n_inf, lo + 3, s=14, marker=TMRK[t], facecolor="none", edgecolor=TCOL[t], lw=0.8, zorder=3)
                n_inf += 1; continue
            if r["gpur"] is None: continue
            y = (r["gpud"] / r["gpur"] - 1) * 100 if c == "gpu1" else (r["gpur"] / r["gpud"] - 1) * 100
            ax.scatter(x, y, s=14, marker=TMRK[t], color=TCOL[t], edgecolor="#fcfcfb", lw=0.5, zorder=3)
    ax.axhline(lo + 6, color="#c3c2b7", lw=0.4, ls=(0, (2, 2)))
    ax.set_xticks(range(len(conds))); ax.set_xticklabels(lab, fontsize=5.3); ax.set_xlim(-0.5, len(conds) - 0.3)
    ax.set_yticks([lo + 3, -20, -10, 0, 10, 20, 30]); ax.set_yticklabels(["gpud\ninfeasible", "\u221220", "\u221210", "0", "10", "20", "30"], fontsize=5.5)
    ax.set_ylim(lo, 38); ax.set_ylabel("co-tenant outcome, GPU decode\nvs GPU resize (%)", fontsize=6)
    ax.text(-0.45, 36, "GPU decode more considerate", fontsize=5, va="top", color="#52514e")
    ax.text(-0.45, -25, "GPU resize more considerate", fontsize=5, va="top", color="#52514e")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], ls="", marker=TMRK[t], color=TCOL[t], ms=3.5, label=l)
          for t, l in (("cls", "classification"), ("det", "detection"), ("seg", "segmentation"))]
    ax.legend(handles=hs, loc="upper right", fontsize=5, handletextpad=0.2, borderaxespad=0.1)
    fig.tight_layout(pad=0.3); fig.savefig(f"{F}/{out}"); plt.close(fig)


def fig_cotenant_timeline(model="yolov8n", seed=6, runtimes=("edgeadart", "edgeadart-typed", "oracle-polite"),
                          tdir="traces_heldout", out=None):

    import gzip
    cols = dict(zip(runtimes, ("#2a78d6", "#eb6834", "#1baf7a")))
    fig, axes = plt.subplots(4, 1, figsize=(7.1, 3.0), sharex=True, gridspec_kw=dict(height_ratios=[1, 1, 0.8, 0.6]))
    pl = {"cpu": 0, "cpus": 1, "gpur": 2, "gpud": 3}; tr0 = None
    for j, rt in enumerate(runtimes):
        tr = json.load(gzip.open(f"{tdir}/{model}_{rt}_s{seed}.json.gz", "rt")); tr0 = tr0 or tr
        t = np.array([r["arrive"] for r in tr["records"]])
        bad = np.array([r["dropped"] or r["lat"] > tr["slo"] for r in tr["records"]])
        edges = np.arange(0, tr["duration"], 1.0)
        miss = [bad[(t >= a) & (t < a + 1)].mean() * 100 if np.any((t >= a) & (t < a + 1)) else np.nan for a in edges]
        ls = "--" if rt == "oracle-polite" else "-"
        axes[0].plot(edges + 0.5, miss, color=cols[rt], lw=0.8, ls=ls, label=rt)
        starts = [b for p, b in tr["bounds"] if p >= 0]; ends = starts[1:] + [tr["duration"]]
        for ph, v in tr["ct_lat"].items():
            P = tr["phases"][int(ph)]
            if not P.get("gpulat"): continue
            hz = float(P["gpulat"].split(":")[1]); lat = np.array([np.nan if x is None else x for x in v["lat_ms"]])
            d0 = ends[int(ph)] - starts[int(ph)] - (len(lat) - 0.5) / hz
            rel = starts[int(ph)] + d0 + np.arange(len(lat)) / hz; e = np.arange(starts[int(ph)] + d0, rel.max(), 1.0)
            p99 = [np.nanpercentile(lat[(rel >= a) & (rel < a + 1)], 99) if np.isfinite(lat[(rel >= a) & (rel < a + 1)]).any()
                   else np.nan for a in e]
            axes[1].plot(e + 0.5, p99, color=cols[rt], lw=0.8, ls=ls)
        ts = np.array([c[0] for c in tr["ctl"]]); ks = [c[2] for c in tr["ctl"]]
        off = (j - (len(runtimes) - 1) / 2) * 0.12
        axes[2].step(ts, [pl[k.split("-")[0]] + off for k in ks], where="post", color=cols[rt], lw=0.8, ls=ls)
        axes[3].step(ts, [int(k.split("-")[1][1:]) + off for k in ks], where="post", color=cols[rt], lw=0.8, ls=ls)
    kind = lambda P: "periodic GPU" if P.get("gpulat") else "best-effort GPU" if P.get("gpu") else "CPU" if P.get("cpu") or P.get("cpulat") else None
    shade = {"periodic GPU": "#d9efe6", "best-effort GPU": "#fbe3d6", "CPU": "#ecebe7"}
    starts = [b for p, b in tr0["bounds"] if p >= 0]; ends = starts[1:] + [tr0["duration"]]
    for (a, b), P in zip(zip(starts, ends), tr0["phases"]):
        k = kind(P)
        for ax in axes:
            if k: ax.axvspan(a, b, color=shade[k], lw=0, zorder=0)
            ax.axvline(a, color="#c3c2b7", lw=0.4, zorder=0)
        lab = (P.get("lat") or ("gpu1" if P.get("gpu") and not P.get("cpu") else "cpu4+gpu1" if P.get("gpu") else "cpu4" if P.get("cpu")
               else "lat_gpu" if P.get("gpulat") else "lat_cpu" if P.get("cpulat") else "none"))
        axes[0].text((a + b) / 2, 1.02, lab, transform=axes[0].get_xaxis_transform(), fontsize=5, ha="center", va="bottom", color="#52514e")
    axes[0].set_ylabel("own miss\n(%/s)"); axes[1].set_ylabel("co-tenant\np99 (ms)")
    axes[2].set_yticks(range(4)); axes[2].set_yticklabels(list(pl)); axes[2].set_ylim(-0.5, 3.5); axes[2].set_ylabel("placement")
    axes[3].set_yticks([1, 3, 5]); axes[3].set_ylim(0.5, 5.5); axes[3].set_ylabel("workers"); axes[3].set_xlabel("time (s)")
    axes[0].legend(ncol=len(runtimes), fontsize=5.5, loc="upper right", bbox_to_anchor=(1, 0.98))
    axes[3].set_xlim(0, tr0["duration"])
    fig.tight_layout(pad=0.3, h_pad=0.15); fig.savefig(f"{F}/{out or f'timeline_{model}_s{seed}.pdf'}"); plt.close(fig)


if __name__ == "__main__":
    what = sys.argv[1:] or ["charac", "breakdown"]
    if "charac" in what: fig_charac()
    if "breakdown" in what: fig_breakdown()
    if "power" in what: fig_power()
    if "reversal" in what: fig_reversal()
    if "thermal" in what: fig_thermal(); fig_thermal("mobilenetv3_small")
    if "timeline" in what: fig_cotenant_timeline(seed=10, out="timeline_heldout_yolov8n_s10.pdf")
