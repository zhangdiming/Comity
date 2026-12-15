import collections, json, os
import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
MODELS = ("mobilenetv3_small", "efficientnet_lite0", "deit_tiny", "yolov8n", "yolo11n", "yolo11n_seg")


def g_of(rows):
    nom = [r for r in rows if r.get("cond") == "nominal" and r["cfg"] != "alone" and r.get("w")]
    g = {}
    for p in sorted({r["placement"] for r in nom}):
        rs = [r for r in nom if r["placement"] == p]
        lo = [r for r in rs if r["load"] == 0.35 and r["workers"] >= 3 and r["depth"] >= 4] or rs
        g[p] = float(np.median([r["gpu_load"] / max(r["thr"], 1e-6) for r in lo]))
    return g


if __name__ == "__main__":
    res = collections.defaultdict(list)
    for m in MODELS:
        rows = [json.loads(l) for f in (f"{R}/charac2_{m}.jsonl", f"{R}/charac3_{m}.jsonl") for l in open(f)]
        g = g_of(rows)
        for r in rows:
            if r["cfg"] != "alone": res[r["cond"]].append((r["gpu_load"] - r["rate"] * g[r["placement"]], r["gpu_load"]))
    mx = lambda c: max(x for x, _ in res[c]); mn = lambda c: min(x for x, _ in res[c])
    out = dict(no_gpu_cotenant_max=max(mx(c) for c in ("nominal", "cpu4", "lat_cpu")),
               **{f"{c}_max": mx(c) for c in ("nominal", "cpu4", "lat_cpu", "lat_gpu")},
               **{f"{c}_min": mn(c) for c in ("gpu1", "cpu4gpu1")},
               lat_gpu_total_max=max(u for _, u in res["lat_gpu"]),
               gpu1_min_below_total_0_9=min(x for x, u in res["gpu1"] if u < 0.9))
    for k, v in out.items(): print(f"{k:28s} {v:.3f}")
    json.dump(out, open(f"{R}/thresholds.json", "w"), indent=1)
