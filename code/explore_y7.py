import collections, glob, gzip, json, os, sys
import numpy as np
from analyze_r4 import phase_rows
from analyze_yield3 import timing, name, PERIODIC
from analyze_y7 import YES, NO, ORIG, NEWM, LOAD

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

if __name__ == "__main__":
    tdir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "traces_y7")
    files = sorted(glob.glob(f"{tdir}/*.json.gz"))
    rows, cov, runs = [], [], []
    for f in files:
        rows += phase_rows(f)[0]
        tr = json.load(gzip.open(f)); m, rt, seed = name(f, tr)
        runs.append(dict(model=m, rt=rt, seed=seed, miss=float(np.mean([r["dropped"] or r["lat"] > tr["slo"] for r in tr["records"]]))))
        for ph, d in timing(tr).items():
            cov.append(dict(model=m, rt=rt, seed=seed, phase=ph, cond=tr["phases"][ph].get("lat"), delay=d.get("delay"),
                            coverage=d.get("coverage")))
    S = {}
    yc = [c for c in cov if c["rt"] == YES and c["phase"] in PERIODIC]
    S["delay_median"] = float(np.median([c["delay"] for c in yc if c["delay"] is not None]))
    S["delay_median_yielding_models"] = float(np.median([c["delay"] for c in yc if c["delay"] is not None and c["model"] != "yolo11n_seg"]))
    S["per_cotenant"] = {ct: dict(delay=float(np.median([c["delay"] for c in yc if c["cond"] == ct and c["delay"] is not None] or [np.nan])),
                                  coverage=float(np.mean([c["coverage"] for c in yc if c["cond"] == ct and c["coverage"] is not None])),
                                  never=sum(1 for c in yc if c["cond"] == ct and c["delay"] is None))
                         for ct in sorted({c["cond"] for c in yc})}
    S["never_yielded"] = [dict(model=c["model"], seed=c["seed"], phase=c["phase"], cond=c["cond"]) for c in yc if c["delay"] is None]
    per = [r for r in rows if r["phase"] in PERIODIC and r.get("miss") is not None]
    over = [r for r in per if r["miss"] > 0.02]
    S["own_miss_over_2pct"] = {rt: dict(n=sum(1 for r in over if r["rt"] == rt), of=sum(1 for r in per if r["rt"] == rt),
                                        by_model=dict(collections.Counter(r["model"] for r in over if r["rt"] == rt)),
                                        by_load=dict(collections.Counter(str(LOAD[r["phase"]]) for r in over if r["rt"] == rt)),
                                        by_cotenant=dict(collections.Counter(r["cond"] for r in over if r["rt"] == rt)))
                               for rt in (YES, NO)}
    S["worst"] = {rt: sorted([dict(model=r["model"], seed=r["seed"], phase=r["phase"], cond=r["cond"], load=LOAD[r["phase"]],
                                   miss=round(r["miss"], 4)) for r in per if r["rt"] == rt], key=lambda x: -x["miss"])[:6]
                  for rt in (YES, NO)}
    S["run_miss_six"] = {rt: float(np.mean([r["miss"] for r in runs if r["rt"] == rt and r["model"] in ORIG])) for rt in (YES, NO)}
    S["run_miss_new"] = {rt: float(np.mean([r["miss"] for r in runs if r["rt"] == rt and r["model"] in NEWM])) for rt in (YES, NO)}
    print(json.dumps(S, indent=1))
    json.dump(S, open(f"{R}/y7_exploratory.json", "w"), indent=1)
