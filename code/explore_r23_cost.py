import collections, glob, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results")
HZ = {"lat_h1": 30, "lat_h2": 100, "lat_h3": 40, "lat_h4": 60}
SLO = {"cls": 50.0, "det": 100.0, "seg": 150.0}
TASK = {"yolo11n": "det", "yolov8n": "det", "yolo11n_seg": "seg", "mobilenetv3_small": "cls",
        "efficientnet_lite0": "cls", "deit_tiny": "cls"}


def cells():
    out, alone = collections.defaultdict(lambda: collections.defaultdict(list)), {}
    for f in sorted(glob.glob(f"{R}/r21a_cells_*.jsonl")):
        if "crashed" in f: continue
        for line in open(f):
            r = json.loads(line)
            if r["arm"] == "alone": alone[(r["model"], r["cotenant"])] = r
            else: out[(r["model"], r["cotenant"], r["load"])][r["arm"]].append(r)
    return out, alone


def summary(k, arms, a):
    m = lambda arm, q: float(np.mean([x[q] for x in arms[arm]]))
    y = arms["yield2"]; sub = sum(x["submitted"] for x in y)
    share = lambda q: 100.0 * sum(x.get(q, 0) for x in y) / sub
    d = dict(model=k[0], cotenant=k[1], load=k[2], cfg=y[0]["cfg"], rate=y[0]["rate"],
             slo_ms=SLO[TASK[k[0]]], ct_job_ms=a["ct_p50"], ct_alone_p99=a["ct_p99"])
    for arm in ("typed", "nowait", "yield2", "shift2"):
        d[f"miss_{arm}"] = 100.0 * m(arm, "miss"); d[f"p50_{arm}"] = m(arm, "p50")
        d[f"r99_{arm}"] = m(arm, "ct_p99") / a["ct_p99"]; d[f"r50_{arm}"] = m(arm, "ct_p50") / a["ct_p99"]
        d[f"ctmiss_{arm}"] = 100.0 * m(arm, "ct_miss")
    for q in ("predict", "react", "off", "gated", "forced", "qforced"): d[f"y2_{q}"] = share(q)
    d["cost"] = d["miss_yield2"] - d["miss_nowait"]
    d["gain99"] = d["r99_nowait"] - d["r99_yield2"]; d["gain50"] = d["r50_nowait"] - d["r50_yield2"]
    d["busy"] = a["ct_p50"] * 1e-3 * HZ[k[1]]
    d["host"] = y[0]["rate"] * m("nowait", "L_ms") * 1e-3
    d["slack_ms"] = d["slo_ms"] - d["p50_nowait"]
    d["cls"] = ("pays" if d["gain99"] >= 0.05 and d["miss_yield2"] <= 2.0 else
                "costly" if d["cost"] > 1.0 else "neutral")
    return d


if __name__ == "__main__":
    c, alone = cells()
    rows = [summary(k, c[k], alone[k[:2]]) for k in sorted(c, key=lambda k: (k[0], k[1], k[2]))]
    print("%-18s %-6s %4s %5s | miss%% ty  now   y2  | r99 ty   now   y2  | r50 now  y2 | react%% forced%% | busy host | cls"
          % ("model", "ct", "load", "rate"))
    for d in rows:
        print("%-18s %-6s %4.2f %5.0f | %5.2f %5.2f %5.2f | %5.2f %5.2f %5.2f | %4.2f %4.2f | %5.1f %5.1f | %4.2f %4.2f | %s"
              % (d["model"], d["cotenant"], d["load"], d["rate"], d["miss_typed"], d["miss_nowait"], d["miss_yield2"],
                 d["r99_typed"], d["r99_nowait"], d["r99_yield2"], d["r50_nowait"], d["r50_yield2"], d["y2_react"],
                 d["y2_forced"], d["busy"], d["host"], d["cls"]))
    by = collections.Counter(d["cls"] for d in rows); print("classes", dict(by))
    for cl in ("pays", "costly", "neutral"):
        s = [d for d in rows if d["cls"] == cl]
        if s: print(cl, "n", len(s), "mean gain99 %.3f cost %.2f react %.1f%% forced %.1f%% busy %.2f host %.2f"
                    % tuple(np.mean([d[q] for d in s]) for q in ("gain99", "cost", "y2_react", "y2_forced", "busy", "host")))
    over = [d for d in rows if d["miss_yield2"] > 2.0]
    print("yield2 over the 2%% budget: %d cells, of which nowait over it: %d" % (len(over), sum(d["miss_nowait"] > 2.0 for d in over)))
    json.dump(dict(rows=rows, classes=dict(by)), open(f"{R}/r23_cost_exploratory.json", "w"), indent=1)
