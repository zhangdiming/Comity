import collections, glob, gzip, json, os
import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"); T = os.path.join(os.path.dirname(R), "traces_r4")
TASK = {"yolo11n": "det", "yolov8n": "det", "yolo11n_seg": "det", "mobilenetv3_small": "cls", "efficientnet_lite0": "cls",
        "deit_tiny": "cls"}

if __name__ == "__main__":
    size = json.load(open(f"{R}/img_sizes.json")); acc = collections.defaultdict(lambda: collections.defaultdict(list))
    for f in sorted(glob.glob(f"{T}/*.json.gz")):
        tr = json.load(gzip.open(f)); m = tr["args"]["model"]
        for r in tr["records"]:
            P = tr["phases"][r["phase"]]
            if r["dropped"] or any(P.get(k) for k in ("cpu", "gpu", "mem", "gpulat", "cpulat")) or r["cfg"].count("-") != 2: continue
            s = r["stages"]; p = r["cfg"].split("-")[0]
            if all(k in s for k in ("start", "dec", "pre", "gpu", "end")):
                acc[(m, p)][r["img"]].append((s["dec"] - s["start"], s["pre"] - s["dec"], s["end"] - s["gpu"]))
    out = {}
    for (m, p), by in sorted(acc.items()):
        imgs = sorted(i for i, v in by.items() if len(v) >= 3)
        if len(imgs) < 50: continue
        x = np.array([size[TASK[m]][i] for i in imgs]) / 1e6
        res = dict(n_img=len(imgs), n_req=sum(len(by[i]) for i in imgs))
        for j, name in enumerate(("decode", "pre", "post")):
            y = np.array([np.median([v[j] for v in by[i]]) for i in imgs]) * 1e3
            r = float(np.corrcoef(x, y)[0, 1]) if y.std() > 0 else None; a, b = np.polyfit(x, y, 1)
            res[name] = dict(median_ms=float(np.median(y)), p10_ms=float(np.percentile(y, 10)), p90_ms=float(np.percentile(y, 90)),
                             cv=float(y.std() / y.mean()), r=r, r2=r * r if r is not None else None, slope_ms_per_mb=float(a))
        out[f"{m}|{p}"] = res
        print(f"{m:18s} {p:5s} imgs {res['n_img']:3d} | " + " | ".join(
            f"{k} {res[k]['median_ms']:.2f} ms [{res[k]['p10_ms']:.2f}-{res[k]['p90_ms']:.2f}] cv {res[k]['cv']:.2f} r2 {res[k]['r2'] or 0:.2f}"
            for k in ("decode", "pre", "post")))
    json.dump(out, open(f"{R}/content_cost.json", "w"), indent=1)
