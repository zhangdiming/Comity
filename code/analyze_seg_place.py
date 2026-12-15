import collections, glob, gzip, json, os
import numpy as np
from analyze_r4 import phase_rows

C = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(C, "results")
TESTS = {"Y3": ("traces_yield3", "announced2-yield", "announced2"),
         "Y4": ("traces_lead", "announced2-yield-lead", "announced2-lead"),
         "Y5": ("traces_unseen", "announced2-yield-lead", "announced2-lead")}
LOAD = {1: 0.6, 3: 0.35, 6: 0.6, 8: 0.6}
MODELS = ("yolo11n_seg", "yolo11n", "yolov8n")


def state(r):
    st = r["stages"]; mode = next((k[2:] for k in st if k.startswith("m_")), "off")
    return ("yield-" + mode) if r["cfg"].endswith("-y") else r["cfg"].split("-")[0]


def run(f, share, jobs, byn, gs):
    tr = json.load(gzip.open(f)); b = dict(tr["bounds"]); phs = sorted(int(k) for k in tr["ct_lat"])
    prow = {r["phase"]: r for r in phase_rows(f)[0] if r.get("ct_p99") is not None}
    recs = sorted((r["arrive"] + r["stages"]["start"], state(r), r["phase"]) for r in tr["records"]
                  if not r["dropped"] and "start" in r["stages"])
    t0 = np.array([x[0] for x in recs]); S = [x[1] for x in recs]
    for _, s, ph in recs:
        if ph in LOAD: share[LOAD[ph]][s] += 1
    for r in tr["records"]:
        st = r["stages"]
        if not r["dropped"] and r["phase"] in LOAD and "m_predict" in st and "gpu" in st:
            gs[(LOAD[r["phase"]], tr["phases"][r["phase"]]["lat"])].append((st["gpu"] - st["gate"]) * 1e3)
    for ph, cr in zip(phs, tr["ct_rel"]):
        if ph not in LOAD or ph not in prow: continue
        lat = np.array([np.nan if x is None else x for x in tr["ct_lat"][str(ph)]["lat_ms"]], float); ok = np.isfinite(lat)
        if ok.sum() < 50: continue
        a = prow[ph]["ct_p99"] / np.nanpercentile(lat, 99)
        rel = np.array([b[ph] + x for x in cr["rel"]]); k = np.searchsorted(t0, rel, side="right") - 1
        nb = tr["phases"][ph]["lat"]
        p50 = tr["alone"][nb]["ct_p50"]
        for i in np.flatnonzero(ok & (k >= 0)):
            jobs[LOAD[ph]][S[k[i]]].append(lat[i] * a); byn[(LOAD[ph], nb)][S[k[i]]].append((lat[i] * a, lat[i] / p50))


if __name__ == "__main__":
    out = {}
    for t, (d, Y, N) in TESTS.items():
        for m in MODELS:
            for arm, rt in (("yield", Y), ("noyield", N)):
                share = collections.defaultdict(collections.Counter); jobs = collections.defaultdict(lambda: collections.defaultdict(list))
                byn = collections.defaultdict(lambda: collections.defaultdict(list)); gs = collections.defaultdict(list)
                for f in sorted(glob.glob(os.path.join(C, d, f"{m}_{rt}_s*.json.gz"))): run(f, share, jobs, byn, gs)
                if gs: out.setdefault(t, {}).setdefault(m, {})["gpu_stage"] = {
                    f"{load}/{nb}": dict(n=len(v), p50=float(np.percentile(v, 50)), p90=float(np.percentile(v, 90)), p99=float(np.percentile(v, 99)))
                    for (load, nb), v in sorted(gs.items()) if len(v) >= 50}
                for (load, nb), g in sorted(byn.items()):
                    out.setdefault(t, {}).setdefault(m, {}).setdefault(arm + "_by", {})[f"{load}/{nb}"] = {
                        s: dict(n=len(v), p99=float(np.percentile([x[0] for x in v], 99)), stretch=float(np.median([x[1] for x in v])))
                        for s, v in sorted(g.items()) if len(v) >= 100}
                for load in sorted(share):
                    n = sum(share[load].values())
                    out.setdefault(t, {}).setdefault(m, {}).setdefault(arm, {})[str(load)] = dict(
                        share={s: round(v / n, 3) for s, v in share[load].most_common()},
                        ct={s: dict(n=len(v), p99=float(np.percentile(v, 99))) for s, v in sorted(jobs[load].items()) if len(v) >= 100},
                        ct_other=float(np.percentile(sum((v for s, v in jobs[load].items() if not s.startswith("yield-")), []) or [np.nan], 99)),
                        ct_all=float(np.percentile(sum(jobs[load].values(), []), 99)))
        print("done", t, flush=True)
    json.dump(out, open(os.path.join(R, "seg_place_exploratory.json"), "w"), indent=1)
    for t, ms in out.items():
        for m, arms in ms.items():
            for arm, ls in arms.items():
                if arm == "gpu_stage":
                    for k, v in ls.items(): print(t, f"{m:12s} gpu_stage  {k:18s} p50 {v['p50']:.1f} p90 {v['p90']:.1f} p99 {v['p99']:.1f} n {v['n']}")
                    continue
                if arm.endswith("_by"):
                    for k, g in ls.items(): print(t, f"{m:12s} {arm:10s} {k:18s}", {s: f"{v['p99']:.2f}/{v['stretch']:.2f}/{v['n']}" for s, v in g.items()})
                    continue
                for load, x in ls.items():
                    print(t, f"{m:12s} {arm:8s} {load:5s} all {x['ct_all']:.2f} other {x['ct_other']:.2f}", json.dumps(x["share"]),
                          {s: f"{v['p99']:.2f}/{v['n']}" for s, v in x["ct"].items()})
