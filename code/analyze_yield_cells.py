import collections, glob, json, os, sys
import numpy as np
from scipy.stats import wilcoxon

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
FILES = sys.argv[1:] or sorted(glob.glob(f"{R}/yield_cells_*.jsonl"))
DEV_MODELS = ("yolo11n", "mobilenetv3_small", "efficientnet_lite0", "yolov8n")
ARMS = ("typed", "oracle", "yield", "predict", "react", "predict-shift")
TASK = {"yolo11n": "det", "yolov8n": "det", "yolo11n_seg": "seg", "mobilenetv3_small": "cls", "efficientnet_lite0": "cls",
        "deit_tiny": "cls"}
TEL = ("power_w", "temp_c", "mem_used_mb", "gpu_load")


def cells(rows):
    alone = {(r["model"], r["cotenant"]): r["ct_p99"] for r in rows if r["arm"] == "alone"}
    g = collections.defaultdict(list)
    for r in rows:
        if r["arm"] != "alone": g[(r["model"], r["cotenant"], r["load"], r["arm"])].append(r)
    out = {}
    for (m, ct, L, arm), rs in g.items():
        mean = lambda k: float(np.mean([r[k] for r in rs if r.get(k) is not None])) if any(r.get(k) is not None for r in rs) else None
        out[(m, ct, L, arm)] = dict(n=len(rs), ct_p99=mean("ct_p99") / alone[(m, ct)], ct_p99_ms=mean("ct_p99"),
                                    ct_miss=mean("ct_miss"), miss=mean("miss"), p99=mean("p99"), gated=mean("gated"),
                                    forced=mean("forced"), wait_s=mean("wait_s"), submitted=mean("submitted"),
                                    predict=mean("predict"), react=mean("react"), off=mean("off"),
                                    **{k: mean(k) for k in TEL})
    return out


def paired(C, a, b, m, sel=lambda k: True):
    ks = sorted({k[:3] for k in C if k[3] == a and sel(k)} & {k[:3] for k in C if k[3] == b and sel(k)})
    ks = [k for k in ks if C[k + (a,)][m] is not None and C[k + (b,)][m] is not None]
    if len(ks) < 6: return None
    x = np.array([C[k + (a,)][m] for k in ks]); y = np.array([C[k + (b,)][m] for k in ks]); d = x - y
    out = dict(n=len(ks), mean_a=float(x.mean()), mean_b=float(y.mean()), median_diff=float(np.median(d)),
               lower=int((d < 0).sum()), higher=int((d > 0).sum()), ties=int((d == 0).sum()),
               p=float(wilcoxon(x, y).pvalue) if np.any(d != 0) else 1.0)
    if m == "ct_p99": out["median_ratio"] = float(np.median(x / y))
    return out


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [None] * len(ps); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run
    return adj


if __name__ == "__main__":
    rows = [json.loads(l) for f in FILES for l in open(f)]
    C = cells(rows); S = {}
    S["primary"] = paired(C, "yield", "typed", "ct_p99")
    CON = {"yield_vs_typed": ("yield", "typed"), "yield_vs_oracle": ("yield", "oracle"), "predict_vs_react": ("predict", "react"),
           "predict_vs_shift": ("predict", "predict-shift")}
    sec = {k: paired(C, x, y, "ct_p99") for k, (x, y) in CON.items()}
    adj = holm([sec[k]["p"] for k in sec])
    for k, p in zip(sec, adj): sec[k]["p_holm"] = p
    S["contrasts"] = sec
    S["service"] = dict(yield_vs_typed_miss=paired(C, "yield", "typed", "miss"),
                        yield_vs_predict_miss=paired(C, "yield", "predict", "miss"),
                        **{f"cells_miss_le_0.02_{arm}": [int(sum(v["miss"] <= 0.02 for k, v in C.items() if k[3] == arm)),
                                                          int(sum(1 for k in C if k[3] == arm))] for arm in ARMS})
    S["per_cotenant"] = {ct: {k: paired(C, x, y, "ct_p99", lambda c, ct=ct: c[1] == ct) for k, (x, y) in CON.items()}
                         for ct in sorted({k[1] for k in C})}
    S["per_task"] = {t: {k: paired(C, x, y, "ct_p99", lambda c, t=t: TASK[c[0]] == t) for k, (x, y) in CON.items()}
                     for t in ("det", "seg", "cls")}
    S["heldout_models"] = {k: paired(C, x, y, "ct_p99", lambda c: c[0] not in DEV_MODELS) for k, (x, y) in CON.items()}
    S["per_arm"] = {arm: {q: float(np.mean([v[q] for k, v in C.items() if k[3] == arm and v[q] is not None]))
                          for q in ("ct_p99", "ct_miss", "miss", "p99", "gated", "forced", "wait_s", "predict", "react", "off") + TEL}
                    for arm in ARMS if any(k[3] == arm for k in C)}
    S["cells"] = {"|".join(map(str, k)): v for k, v in sorted(C.items(), key=lambda kv: str(kv[0]))}
    json.dump(S, open(f"{R}/yield_cells_summary.json", "w"), indent=1)
    print(f"{'model':18s} {'co-tenant':9s} {'load':>4s} " + " ".join(f"{a:>17s}" for a in ARMS))
    for k in sorted({k[:3] for k in C}):
        cell = lambda a: C.get(k + (a,))
        print(f"{k[0]:18s} {k[1]:9s} {k[2]:4.2f} " + " ".join(
            f"{cell(a)['ct_p99']:6.2f} m{cell(a)['miss']:6.3f}   " if cell(a) else f"{'-':>17s}" for a in ARMS))
    print("per task", json.dumps(S["per_task"]))
    print("primary", json.dumps(S["primary"]))
    for k, v in sec.items(): print(k, json.dumps(v))
    print("service", json.dumps(S["service"]))
    print("held-out models", json.dumps(S["heldout_models"]))
    for arm, v in S["per_arm"].items(): print(arm, {q: round(x, 3) for q, x in v.items()})
