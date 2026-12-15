import collections, glob, gzip, json, os
import numpy as np
C = os.path.dirname(os.path.abspath(__file__))
TESTS = {"Y4": "traces_lead", "Y5": "traces_unseen"}; ARM = "announced2-yield-lead"; LOAD = {1: 0.6, 3: 0.35, 6: 0.6, 8: 0.6}
MODELS = ("yolo11n_seg", "yolo11n", "yolov8n")
out = {}
for t, d in TESTS.items():
    for m in MODELS:
        acc = collections.defaultdict(lambda: collections.defaultdict(list))
        for f in sorted(glob.glob(os.path.join(C, d, f"{m}_{ARM}_s*.json.gz"))):
            tr = json.load(gzip.open(f)); b = dict(tr["bounds"]); phs = sorted(int(k) for k in tr["ct_lat"])
            for ph, cr in zip(phs, tr["ct_rel"]):
                if ph not in LOAD: continue
                lat = np.array([np.nan if x is None else x for x in tr["ct_lat"][str(ph)]["lat_ms"]], float)
                rel = np.array([b[ph] + x for x in cr["rel"]]); ok = np.isfinite(lat); s0, s1 = rel[ok], rel[ok] + lat[ok] / 1000
                for r in tr["records"]:
                    if r["phase"] != ph or r["dropped"] or "gate" not in r["stages"] or "gpu" not in r["stages"]: continue
                    st = r["stages"]; mode = next((k[2:] for k in st if k.startswith("m_")), "off")
                    g0, g1 = r["arrive"] + st["gate"], r["arrive"] + st["gpu"]
                    j = np.searchsorted(s0, g1); ov = bool(np.any(s1[max(0, j - 5):j] > g0))
                    A = acc[(LOAD[ph], mode)]; A["ov"].append(ov); A["gpu_ms"].append((g1 - g0) * 1e3)
                    A["waited"].append(st["gate"] - st.get("gate0", st["gate"]) > 1e-4); A["forced"].append("forced" in st)
        for (load, mode), A in sorted(acc.items()):
            n_all = sum(len(acc[k]["ov"]) for k in acc if k[0] == load)
            out.setdefault(t, {}).setdefault(m, {}).setdefault(str(load), {})[mode] = dict(
                share=len(A["ov"]) / n_all, overlap=float(np.mean(A["ov"])), gpu_ms=float(np.median(A["gpu_ms"])),
                waited=float(np.mean(A["waited"])), forced=float(np.mean(A["forced"])), n=len(A["ov"]))
json.dump(out, open(os.path.join(C, "results", "seg_gate_exploratory.json"), "w"), indent=1)
for t, ms in out.items():
    for m, ls in ms.items():
        for load, modes in ls.items():
            print(t, f"{m:12s}", load, "  ".join(f"{k}: sh {v['share']:.2f} ov {v['overlap']:.2f} gpu {v['gpu_ms']:.1f} wait {v['waited']:.2f} forced {v['forced']:.3f}" for k, v in modes.items()))
