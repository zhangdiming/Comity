import glob, gzip, json, os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
R = next(d for d in (os.path.join(HERE, "results"), os.path.join(HERE, "..", "code", "results")) if os.path.isdir(d))
T7 = next((d for d in (os.path.join(HERE, "traces_y7"), os.path.join(HERE, "..", "code", "traces_y7")) if os.path.isdir(d)), None)

MODELS_Y7 = ("mobilenetv3_small", "efficientnet_lite0", "deit_tiny", "yolov8n", "yolo11n", "yolo11n_seg", "yolov8s", "yolo11s")
MODELS_C1 = ("mobilenetv3_small", "efficientnet_lite0", "deit_tiny", "yolov8n", "yolo11n", "yolo11n_seg")
SEG_MODELS = ("yolo11n_seg", "yolov8n_seg")

out = {}


if T7 is not None:
    audit = {"models": {}, "total_runs": 0, "total_completed": 0, "total_yielding": 0,
             "total_waited_gt_0p1ms": 0, "total_yielding_compared": 0, "mismatches_yielding_vs_nonyielding": 0,
             "mismatches_within_any_placement_img": 0}
    for m in MODELS_Y7:
        paths = sorted(glob.glob(os.path.join(T7, f"{m}_announced2-*_s*.json.gz")))
        ref_ny = {}
        seen_all = {}
        n_comp = n_y = n_wait = n_y_cmp = mis_y = mis_all = 0
        y_cfgs, ny_cfgs = set(), set()
        for p in paths:
            audit["total_runs"] += 1
            with gzip.open(p) as fh:
                tr = json.load(fh)
            for r in tr["records"]:
                if r.get("dropped") or not r.get("result"):
                    continue
                n_comp += 1
                cfg = r["cfg"]
                place = cfg.split("-")[0]
                key = (place, r["img"])
                res = r["result"]
                if key not in seen_all:
                    seen_all[key] = res
                elif seen_all[key] != res:
                    mis_all += 1
                if cfg.endswith("-y"):
                    n_y += 1
                    y_cfgs.add(cfg)
                    st = r.get("stages", {})
                    if (st.get("gate", 0.0) - st.get("gate0", 0.0)) > 1e-4:
                        n_wait += 1
                    if key in ref_ny:
                        pass
                else:
                    ny_cfgs.add(cfg)
                    if key not in ref_ny:
                        ref_ny[key] = res

        for p in paths:
            with gzip.open(p) as fh:
                tr = json.load(fh)
            for r in tr["records"]:
                if r.get("dropped") or not r.get("result") or not r["cfg"].endswith("-y"):
                    continue
                key = (r["cfg"].split("-")[0], r["img"])
                if key in ref_ny:
                    n_y_cmp += 1
                    if r["result"] != ref_ny[key]:
                        mis_y += 1
        audit["models"][m] = {
            "runs": len(paths), "completed": n_comp, "yielding": n_y, "waited_gt_0p1ms": n_wait,
            "yielding_compared": n_y_cmp, "yielding_configs": sorted(y_cfgs), "nonyielding_configs": len(ny_cfgs),
            "mismatches_yielding_vs_nonyielding": mis_y, "mismatches_within_any_placement_img": mis_all,
        }
        audit["total_completed"] += n_comp
        audit["total_yielding"] += n_y
        audit["total_waited_gt_0p1ms"] += n_wait
        audit["total_yielding_compared"] += n_y_cmp
        audit["mismatches_yielding_vs_nonyielding"] += mis_y
        audit["mismatches_within_any_placement_img"] += mis_all
    out["yield_output_audit_y7"] = audit
else:

    prev = os.path.join(R, "r26_audit_quantiles_exploratory.json")
    if os.path.exists(prev):
        out["yield_output_audit_y7"] = json.load(open(prev)).get("yield_output_audit_y7")


calib = json.load(open(os.path.join(R, "r24_neigh_calib.json")))["neigh"]
QS = (0.50, 0.75, 0.85, 0.90, 0.95, 0.98, 0.99)


def cell_quantiles(model):
    rows = [json.loads(line) for line in open(os.path.join(R, f"r24c1_cells_{model}.jsonl"))]
    by_ca = defaultdict(list)
    for r in rows:
        if r.get("arm") in ("typed", "nowait", "yield2", "yield3"):
            ap99 = calib[r["cotenant"]]["alone"]["p99"]

            by_ca[(r["cotenant"], r["load"], r["arm"])].extend([1e9 if x is None else x / ap99 for x in r["ct_lat"]])
    res = {}
    for arm in ("typed", "nowait", "yield2", "yield3"):
        q_cells, late15_cells = [], []
        for (nb, ld, a), vals in sorted(by_ca.items()):
            if a != arm:
                continue
            s = sorted(vals); n = len(s)
            fin = [x for x in s if x < 1e8]
            q_cells.append([fin[int(q * (len(fin) - 1))] for q in QS])
            late15_cells.append(100.0 * sum(x > 1.5 for x in s) / n)
        res[arm] = {
            "quantiles": {f"p{int(q*100)}": round(sum(c[i] for c in q_cells) / len(q_cells), 4) for i, q in enumerate(QS)},
            "late15_pct": round(sum(late15_cells) / len(late15_cells), 4),
            "cells_p75_lower_than_typed": (
                sum(1 for idx, (nb, ld, a) in enumerate(k for k in sorted(by_ca) if k[2] == arm)
                    if q_cells[idx][1] < sorted_typed[idx][1]) if arm != "typed" else None
            ),
        }
        if arm == "typed":
            sorted_typed = q_cells
    return res


q_models = {m: cell_quantiles(m) for m in (*MODELS_C1, "yolov8n_seg")}
admitted5 = [m for m in MODELS_C1 if m != "yolo11n_seg"]
q_admitted_mean = {}
for arm in ("typed", "nowait", "yield2", "yield3"):
    q_admitted_mean[arm] = {
        "quantiles": {k: round(sum(q_models[m][arm]["quantiles"][k] for m in admitted5) / len(admitted5), 4)
                      for k in (f"p{int(q*100)}" for q in QS)},
        "late15_pct": round(sum(q_models[m][arm]["late15_pct"] for m in admitted5) / len(admitted5), 4),
    }
out["deadline_quantiles"] = {"per_model": q_models, "admitted5_mean": q_admitted_mean}


alone_ho = {}
for m in MODELS_C1:
    for line in open(os.path.join(R, f"charac4_{m}.jsonl")):
        r = json.loads(line)
        if r.get("cfg") == "alone" and r.get("cond", "").startswith("lat_h"):
            alone_ho[(m, r["cond"])] = r["ct_p99"]

pred_react = {}
for m in MODELS_C1:
    rows = [json.loads(line) for line in open(os.path.join(R, f"yield_cells_{m}.jsonl"))]
    by_ca = defaultdict(list)
    g_vals = []
    for r in rows:
        if r.get("arm") in ("predict", "react", "predict-shift", "typed"):
            ap99 = r.get("alone_p99") or alone_ho.get((m, r["cotenant"]))
            if ap99:
                by_ca[(r["cotenant"], r["load"], r["arm"])].append(r["ct_p99"] / ap99)
            if r.get("arm") == "predict" and r.get("G_ms"):
                g_vals.append(r["G_ms"])
    arms_m = {}
    for arm in ("typed", "predict", "react", "predict-shift"):
        cells_v = [sum(v) / len(v) for (nb, ld, a), v in sorted(by_ca.items()) if a == arm]
        arms_m[arm] = round(sum(cells_v) / len(cells_v), 4) if cells_v else None
    pred_react[m] = {"G_ms_mean": round(sum(g_vals) / len(g_vals), 3) if g_vals else None, "r99": arms_m}
out["predict_vs_react_by_model"] = pred_react


calib_ratios = {}
for m in ("yolov8n", "yolo11n", "deit_tiny", "efficientnet_lite0", "mobilenetv3_small", "yolo11n_seg", "yolov8s", "yolo11s", "yolov8n_seg"):
    cf = os.path.join(R, f"yield6_cells_{m}.jsonl")
    if not os.path.exists(cf):
        cf = os.path.join(R, f"y7_calib_{m}.jsonl")
    by_c = defaultdict(list)
    for line in open(cf):
        r = json.loads(line)
        if not r.get("mps") and r.get("arm") in ("typed", "yield2"):
            by_c[(r["cotenant"], r["load"], r["arm"])].append(r)
    keys = sorted({(c, ld) for c, ld, a in by_c if a == "typed" and ld < 0.8}
                  & {(c, ld) for c, ld, a in by_c if a == "yield2" and ld < 0.8})
    m_stat = lambda c, ld, a, q: sum(x[q] for x in by_c[(c, ld, a)]) / len(by_c[(c, ld, a)])
    r50 = sum(m_stat(c, ld, "yield2", "ct_p50") / m_stat(c, ld, "typed", "ct_p50") for c, ld in keys) / len(keys)
    r99 = sum(m_stat(c, ld, "yield2", "ct_p99") / m_stat(c, ld, "typed", "ct_p99") for c, ld in keys) / len(keys)
    calib_ratios[m] = {"source": os.path.basename(cf), "n_ratio_cells": len(keys),
                       "p50_ratio": round(r50, 4), "p99_ratio": round(r99, 4)}
out["calibration_p50_p99_ratios"] = calib_ratios

out_path = os.path.join(R, "r26_audit_quantiles_exploratory.json")
with open(out_path, "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=2)
print(json.dumps(out, indent=2))
