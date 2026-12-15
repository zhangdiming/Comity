import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
R = next(d for d in (os.path.join(HERE, "results"), os.path.join(HERE, "..", "code", "results"),
                     os.path.join(HERE, "..", "..", "..", "..", "code", "results")) if os.path.isdir(d))
S = json.load(open(f"{R}/review3_exploratory.json"))
F = json.load(open(f"{R}/fixed_polite_exploratory.json"))
G = json.load(open(f"{R}/be_gpu_exploratory.json"))
NAME = dict(deit_tiny="DeiT-Tiny", efficientnet_lite0="EfficientNet-Lite0", mobilenetv3_small="MobileNetV3-Small", yolo11n="YOLO11n",
            yolo11n_seg="YOLO11n-seg", yolov8n="YOLOv8n", yolov8s="YOLOv8s", yolo11s="YOLO11s")
ORDER = ("mobilenetv3_small", "efficientnet_lite0", "deit_tiny", "yolov8n", "yolo11n", "yolo11n_seg", "yolov8s", "yolo11s")


def p(x):
    if x >= 0.001: return f"{x:#.2g}"
    m, e = f"{x:.1e}".split("e"); return f"${m}\\times10^{{{int(e)}}}$"


def sgn(x, d=3): return f"${x:+.{d}f}$".replace("+", "+") if x >= 0 else f"${x:.{d}f}$"


print("% run-level table")
rows = [("Held-out kind", S["kind"]["heldout"]), ("Heavier kind", S["kind"]["heavy"]), ("Duty-cycled kind$^{a}$", S["kind"]["duty"]),
        ("Yield test 1", S["timeline"]["yield1"]["hypotheses"]["primary"])]
for t in ("yield2", "yield3", "yield4", "yield5"):
    for h in ("H1", "H2"): rows.append((f"Yield test {t[-1]} {h}", S["timeline"][t]["hypotheses"][h]))
for lab, v in rows:
    print(f"{lab} & {v['n']} & {sgn(v['mean'])} & {p(v['p'])} & {v['runs_lower']}/{v['n_runs']} & {p(v['p_run'])} & "
          f"{sgn(v['run_ci'][0])}, {sgn(v['run_ci'][1])} & {sgn(v['icc'], 2) if v['icc'] < 0 else format(v['icc'], '.2f')} & {v['design_effect']:.2f}\\\\")

print("% own-cost table")
for t in ("yield1", "yield2", "yield3", "yield4", "yield5"):
    c = S["timeline"][t]["own_cost"]
    print(f"Yield test {t[-1]} & {c['n_runs']} runs & {100 * c['mean_a']:.2f} & {100 * c['mean_b']:.2f} & {sgn(100 * c['diff'], 2)} & "
          f"{sgn(100 * c['ub95_boot'], 2)} & {sgn(100 * c['ub95_t'], 2)}\\\\")
for name, k, lab in (("cell1", "yield-vs-typed", "Cell 1, \\emph{yield}"), ("cell2", "yield2-vs-typed", "Cell 2, \\emph{yield2}"),
                     ("cell2", "yield-vs-typed", "Cell 2, \\emph{yield}"), ("cell2", "mps-low-vs-typed", "Cell 2, \\emph{mps-low}"),
                     ("cell2", "aimd-vs-typed", "Cell 2, \\emph{aimd}")):
    c = S["cells"][name][k]
    print(f"{lab} & {c['n_cells']} cells & {100 * c['mean_a']:.2f} & {100 * c['mean_b']:.2f} & {sgn(100 * c['diff'], 2)} & "
          f"{sgn(100 * c['ub95_cells'], 2)} & {sgn(100 * c['ub95_models'], 2)}\\\\")

print("% per (model, load) own-miss difference, points; bold > 1 point; dagger: comparator <= 2% and yielding > 2%")
print("% (a) timeline tests, then (b) cell tests (2026-10-31: split in two panels for legibility)")
y = {m: d["yields"] for m, d in json.load(open(f"{R}/y7_rule.json"))["models"].items()}
def pts(a, b, paren=False):
    d = 100 * (a - b)
    s = "0.0" if abs(d) < 0.05 else (f"{d:.1f}" if d > 0 else f"$-${-d:.1f}")
    if d > 1: s = f"\\textbf{{{s}}}"
    if b <= 0.02 < a: s += "$^\\dagger$"
    return f"({s})" if paren else s
for m in ORDER:
    cells = []
    for t in ("yield1", "yield2", "yield3", "yield4", "yield5"):
        pl = S["timeline"][t]["per_load"].get(m)
        for L in ("0.35", "0.6", "0.8"):
            if not pl or pl[L]["yield"] is None: cells.append("--"); continue
            cells.append(pts(pl[L]["yield"], pl[L]["noyield"], paren=(t == "yield5" and not y[m])))
    print(f"{NAME[m]} & " + " & ".join(cells) + "\\\\")
print("% (b)")
for m in ORDER:
    cells = []
    for name, arm in (("cell1", "yield"), ("cell2", "yield2")):
        pl = S["cells"][name]["per_model_load"].get(m)
        for L in ("0.35", "0.6", "0.8"):
            if not pl or L not in pl: cells.append("--"); continue
            cells.append(pts(pl[L][arm], pl[L]["typed"]))
    if any(c != "--" for c in cells): print(f"{NAME[m]} & " + " & ".join(cells) + "\\\\")

print("% per-model effect sizes (run means, t 95%)")
for m in ORDER:
    out = []
    for src in (S["kind_per_model"]["heldout"], S["kind_per_model"]["heavy"], S["timeline"]["yield5"]["per_model"]):
        v = src.get(m)
        out.append(f"{sgn(v['mean'])} & {sgn(v['t_ci'][0])}, {sgn(v['t_ci'][1])} & {v['runs_lower']}/{v['n_runs']}" if v else "-- & -- & --")
    print(f"{NAME[m]} & " + " & ".join(out) + "\\\\")
for t in ("yield1", "yield2", "yield3", "yield4"):
    for g, lab in (("dev", "development"), ("deit_seg", "DeiT-Tiny, YOLO11n-seg")):
        v = S["timeline"][t]["dev_vs_new"][g]
        print(f"% {t} {lab}: {sgn(v['mean'])} [{sgn(v['t_ci'][0])}, {sgn(v['t_ci'][1])}] {v['runs_lower']}/{v['n_runs']} p_run {p(v['p_run'])}")
print("% seg refusal", S["timeline"]["yield5"]["per_model"]["_seg_refusal"])
print("% LOO", json.dumps(S["check_loo"]))

print("% probes")
used = {"mobilenetv3_small_fp16:120": "\\textsf{lat\\_fast}", "deit_tiny_fp16:50": "\\textsf{lat\\_vit}", "yolov8s_fp16:20": "\\textsf{lat\\_slow}",
        "yolo11n_fp16:50": "\\textsf{lat\\_jit}", "yolo11n_fp16:25": "\\textsf{lat\\_pair} (each)", "yolov8n_fp16:60": "reference",
        "mobilenetv3_small_fp32:90": "\\textsf{lat\\_n1}", "deit_tiny_fp16:80": "\\textsf{lat\\_n2}", "efficientnet_lite0_fp32:60": "\\textsf{lat\\_n3}",
        "yolov8n_fp32:30": "\\textsf{lat\\_n4}", "yolo11s_fp16:25": "\\textsf{lat\\_n5}"}
why = {"mobilenetv3_small_fp16:60": "period not shorter than 10~ms", "deit_tiny_fp16:30": "smaller share than 50~Hz",
       "yolov8s_fp16:15": "225 jobs per phase, not 300", "yolo11n_fp32:30": "period and share of YOLOv8n FP32",
       "yolov8s_fp16:40": "YOLOv8s is a new service model", "efficientnet_lite0_fp16:60": "FP32 engines and other periods taken",
       "yolov8n_fp16:40": "FP32 engines and other periods taken", "yolo11n_seg_fp16:20": "FP32 engines and other periods taken"}
for test, f in (("4", "unseen_probe.jsonl"), ("5", "y7_probe.jsonl")):
    for l in open(f"{R}/{f}"):
        r = json.loads(l); mdl, hz = r["cand"].split(":"); eng, prec = mdl.rsplit("_", 1)
        print(f"{test} & {NAME.get(eng, eng)} {prec.upper()} at {hz}~Hz & {100 * r['gpu_load']:.1f} & {r['ct_p50']:.2f} & {r['ct_p99']:.2f} & "
              f"{used.get(r['cand'], '--')} & {why.get(r['cand'], '')}\\\\")

print("% fixed neighbour-aware configuration")
for ev, lab in (("heldout", "Held-out"), ("heavy", "Heavier"), ("duty", "Duty-cycled")):
    P = F[ev]["pooled"]
    def cell(k, be=True):
        v = P.get(k)
        if not v: return "-- & --" + (" & --" if be else "")
        s = f"{v['nb']:.3f} & {100 * v['miss']:.2f}"
        if be:
            if k.endswith("_measured"):
                g = G.get(ev, {}).get("registered", {}).get(k[:-len("_measured")])
                s += f" & {g['ct_gpu_thr']:.3f}" if g else " & --"
            else:
                s += f" & {v['be_thr']:.3f}" if v.get("be_thr") is not None else " & --"
        return s
    print(f"% {ev}: " + " | ".join(f"{k}: {cell(k)}" for k in ("async_best_cells", "fixed_polite_0.02_cells", "fixed_polite_0.005_cells",
                                                                  "async-best_measured", "edgeadart-typed_measured", "edgeadart_measured",
                                                                  "oracle-polite_measured", "known-kind_measured")))
    print(f"%   error {P['async_best_cell_error']:+.3f} be(gpu1 only) {G.get(ev, {}).get('async_best_cell_error_gpu')} within "
          f"{P['fixed_polite_0.02_cells']['n_within']} {P['fixed_polite_0.005_cells']['n_within']}")
