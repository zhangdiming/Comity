import bisect, collections, glob, gzip, json, os, sys
import numpy as np
from analyze_r4 import phase_rows
from analyze_heldout import paired, steady_rows

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
TDIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "traces_yield")
PERIODIC = (1, 3, 5, 6, 8)
RTS = ("edgeadart-typed", "announced", "announced-yield", "announced-react")
TASK = dict(yolo11n="det", yolov8n="det", yolo11n_seg="seg", mobilenetv3_small="cls", efficientnet_lite0="cls", deit_tiny="cls")
HELDOUT = ("yolo11n_seg", "deit_tiny")


def name(f, tr):
    m = tr["args"]["model"]; rt, seed = os.path.basename(f)[len(m) + 1:-8].rsplit("_s", 1)
    return m, rt, int(seed)


def coverage(tr):

    b = dict(tr["bounds"]); recs = sorted(tr["records"], key=lambda r: r["arrive"]); ta = [r["arrive"] for r in recs]
    out = {}
    for ph, v in tr["ct_lat"].items():
        P = tr["phases"][int(ph)]; te = b.get(int(ph) + 1, tr["duration"]); per = 1.0 / float(P["gpulat"].split(":")[1])
        lat = v["lat_ms"]; n = len(lat); on, off = [], []
        for i, x in enumerate(lat):
            if x is None: continue
            k = bisect.bisect_right(ta, te - (n - i) * per) - 1
            (on if k >= 0 and recs[k]["cfg"].endswith("-y") else off).append(x / tr["alone"][P["lat"]]["ct_p99"])
        out[int(ph)] = (on, off)
    return out


def test(rows, a, b, sel, phases=PERIODIC):
    r = paired(rows, a, b, "ct_p99", phases, sel)
    return r and {k: r[k] for k in ("n", "mean_diff", "lower", "higher", "p")}


if __name__ == "__main__":
    files = sorted(glob.glob(f"{TDIR}/*.json.gz")); rows, X = [], {}
    for f in files: rows += phase_rows(f)[0]
    steady = steady_rows(files)
    lvl = lambda rs, rt, sel=lambda r: True: float(np.mean([r["ct_p99"] for r in rs if r["rt"] == rt and r["phase"] in PERIODIC
                                                            and r.get("ct_p99") is not None and sel(r)]))
    X["levels"] = {lab: {rt: lvl(rs, rt) for rt in RTS} for lab, rs in (("whole", rows), ("steady", steady))}
    X["levels_no_h2_08"] = {lab: {rt: lvl(rs, rt, lambda r: r["phase"] != 5) for rt in RTS} for lab, rs in (("whole", rows), ("steady", steady))}
    X["steady_per_model"] = {m: {rt: lvl(steady, rt, lambda r, m=m: r["model"] == m) for rt in RTS} for m in TASK}
    X["steady_per_cotenant"] = {ct: test(steady, "announced-yield", "announced", lambda r, ct=ct: r["cond"] == ct)
                                for ct in ("lat_h1", "lat_h2", "lat_h3", "lat_h4")}
    X["steady_per_phase"] = {ph: test(steady, "announced-yield", "announced", lambda r, ph=ph: r["phase"] == ph) for ph in PERIODIC}
    for lab, rs in (("whole", rows), ("steady", steady)):
        X[f"per_task_{lab}"] = {t: test(rs, "announced-yield", "announced", lambda r, t=t: TASK[r["model"]] == t) for t in ("det", "seg", "cls")}
        X[f"per_model_{lab}"] = {m: test(rs, "announced-yield", "announced", lambda r, m=m: r["model"] == m) for m in TASK}
        X[f"heldout_{lab}"] = test(rs, "announced-yield", "announced", lambda r: r["model"] in HELDOUT)
        X[f"dev_{lab}"] = test(rs, "announced-yield", "announced", lambda r: r["model"] not in HELDOUT)

    st = [json.loads(l) for l in open(f"{R}/yield_tl_stats.jsonl")]
    X["modes"] = {rt: {q: float(np.mean([s["gate"][q] / s["gate"]["submitted"] for s in st if s["rt"] == rt]))
                       for q in ("predict", "react", "off", "gated", "forced")} for rt in RTS}

    run = collections.defaultdict(list); cov = collections.defaultdict(lambda: collections.defaultdict(lambda: ([], [])))
    for f in files:
        tr = json.load(gzip.open(f)); m, rt, seed = name(f, tr); tel = tr["telemetry"]
        g = lambda k: [s[k] for s in tel if s.get(k) is not None]
        run[rt].append(dict(model=m, seed=seed, fallbacks=sum(1 for e in tr["ctl_events"] if len(e) > 1 and e[1] == "fallback"),
                            miss=float(np.mean([r["dropped"] or r["lat"] > tr["slo"] for r in tr["records"]])),
                            power=float(np.mean(g("power_w"))), power_max=float(max(g("power_w"))), tj_max=float(max(g("temp_c"))),
                            throttle=int(max(g("throttle") or [0])), clk_cap=int(max(g("clk_cap") or [0])),
                            gpu_mhz_min=float(min(g("gpu_mhz"))), mem_used_max=float(max(g("mem_used_mb"))),
                            rss_max=float(max(g("rss_mb"))), tj_start=tr.get("tj_start"), cooldown_s=tr.get("cooldown_s")))
        if rt in ("announced-yield", "announced-react"):
            for ph, (on, off) in coverage(tr).items():
                cov[rt][ph][0].extend(on); cov[rt][ph][1].extend(off)
                cov[rt]["all"][0].extend(on); cov[rt]["all"][1].extend(off)
    X["runs"] = {rt: {k: (float(np.mean([r[k] for r in v])) if k not in ("power_max", "tj_max", "mem_used_max", "rss_max", "throttle", "clk_cap")
                          else float(max(r[k] for r in v))) for k in v[0] if k not in ("model", "seed")}
                 | dict(gpu_mhz_min=float(min(r["gpu_mhz_min"] for r in v)), miss_max=float(max(r["miss"] for r in v)),
                        miss_per_task={t: float(np.mean([r["miss"] for r in v if TASK[r["model"]] == t])) for t in ("det", "seg", "cls")})
                 for rt, v in run.items()}
    X["coverage_exploratory"] = {rt: {str(ph): dict(share_on=len(on) / max(1, len(on) + len(off)),
                                                    p99_on=float(np.percentile(on, 99)) if len(on) > 50 else None,
                                                    p99_off=float(np.percentile(off, 99)) if len(off) > 50 else None)
                                      for ph, (on, off) in d.items()} for rt, d in cov.items()}
    json.dump(X, open(f"{R}/yield_tl_extra.json", "w"), indent=1)
    print(json.dumps(X, indent=1))
