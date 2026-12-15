import json, os, sys
import numpy as np
from analyze_heldout import R

MODELS = ("yolo11n", "mobilenetv3_small", "efficientnet_lite0", "yolov8n", "yolo11n_seg", "deit_tiny")
FEAS = lambda rs: [r for r in rs if r["miss"] <= min(x["miss"] for x in rs) + 0.005 and r["miss"] <= 0.02]
LOADS = (0.35, 0.6)


def load(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def cells(rows):
    out = {}
    for r in rows:
        if r["cfg"] != "alone" and r.get("load") in LOADS: out.setdefault((r["cond"], r["load"]), []).append(r)
    return out


def best(cell, alone, cond):
    ok = FEAS(cell)
    if cond == "gpu1":
        f = lambda r: r["ct_gpu_rate"] / alone["ct_gpu_rate"] if r.get("ct_gpu_rate") else None
        pick = max
    else:
        f = lambda r: r.get("ct_p99"); pick = min
    v = {}
    for p in ("gpur", "gpud"):
        xs = [f(r) for r in ok if r["placement"] == p and f(r) is not None]
        v[p] = pick(xs) if xs else None
    v["n_feas"] = len(ok); v["best_miss"] = min(r["miss"] for r in cell)
    return v


def counts(table):
    out = {}
    for cond in ("gpu1", "lat_gpu"):
        xs = [t for t in table if t["cond"] == cond and t["gpur"] is not None and t["gpud"] is not None]
        rev = sum(t["gpur"] > t["gpud"] for t in xs) if cond == "gpu1" else sum(t["gpud"] < t["gpur"] for t in xs)
        out[cond] = dict(reversed=rev, both=len(xs),
                         gpud_infeasible=sum(t["gpud"] is None and t["gpur"] is not None for t in table if t["cond"] == cond),
                         gpur_infeasible=sum(t["gpur"] is None and t["gpud"] is not None for t in table if t["cond"] == cond),
                         neither=sum(t["gpur"] is None and t["gpud"] is None for t in table if t["cond"] == cond))
    return out


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "15W"
    main, pm, clocks = [], [], {}
    for m in MODELS:
        base = load(f"{R}/charac2_{m}.jsonl") + load(f"{R}/charac3_{m}.jsonl")
        rows = load(f"{R}/charac_pm{mode}_{m}.jsonl")
        if not rows: continue
        for tag, rs, dst in (("main", base, main), (mode, rows, pm)):
            alone = {r["cond"]: r for r in rs if r["cfg"] == "alone"}
            for (cond, L), cell in sorted(cells(rs).items()):
                if cond not in ("gpu1", "lat_gpu"): continue
                dst.append(dict(model=m, cond=cond, load=L, **best(cell, alone[cond], cond)))
        meas = [r for r in rows if r["cfg"] != "alone"]
        clocks[m] = dict(gpu_mhz_max=max(r["gpu_mhz"] for r in meas if r.get("gpu_mhz")),
                         cpu_mhz_max=max(r["cpu_mhz"] for r in meas if r.get("cpu_mhz")),
                         power_w=float(np.mean([r["power_w"] for r in meas if r.get("power_w")])),
                         power_w_main=float(np.mean([r["power_w"] for r in base if r["cfg"] != "alone" and r.get("load") in LOADS
                                                      and r["cond"] in ("gpu1", "lat_gpu") and r.get("power_w")])),
                         temp_max=max(r["temp_c"] for r in meas if r.get("temp_c")),
                         rows=len(rows))

    key = lambda t: (t["model"], t["cond"], t["load"])
    pm_by = {key(t): t for t in pm}
    paired = [(t, pm_by[key(t)]) for t in main if key(t) in pm_by]
    agree = {c: sum((a["gpur"] > a["gpud"]) == (b["gpur"] > b["gpud"]) for a, b in paired if a["cond"] == c
                    and None not in (a["gpur"], a["gpud"], b["gpur"], b["gpud"])) for c in ("gpu1", "lat_gpu")}
    res = dict(mode=mode, models=sorted(clocks), counts_main=counts(main), counts_pm=counts(pm), same_direction=agree,
               cells_main=main, cells_pm=pm, clocks=clocks)
    suf = "" if mode == "15W" else f"_{mode}"
    json.dump(res, open(f"{R}/pm_summary{suf}.json", "w"), indent=1)
    with open(f"{R}/pm_analysis{suf}.txt", "w") as fh:
        def w(*a):
            s = " ".join(map(str, a)); print(s); fh.write(s + "\n")
        w(f"models {sorted(clocks)}")
        for c in ("gpu1", "lat_gpu"):
            a, b = res["counts_main"][c], res["counts_pm"][c]
            what = "gpur keeps more co-tenant throughput" if c == "gpu1" else "gpud gives the lower co-tenant p99"
            w(f"{c}: {what}: main {a['reversed']}/{a['both']} (gpud infeasible {a['gpud_infeasible']}, gpur infeasible "
              f"{a['gpur_infeasible']}, neither {a['neither']}) | {mode} {b['reversed']}/{b['both']} (gpud infeasible "
              f"{b['gpud_infeasible']}, gpur infeasible {b['gpur_infeasible']}, neither {b['neither']}); same direction in "
              f"{agree[c]} cells with both placements feasible in both")
        for t in pm:
            a = next((x for x in main if key(x) == key(t)), {})
            fmt = lambda x: "-" if x is None else f"{x:.3f}"
            w(f"  {t['model']:18s} {t['cond']:7s} {t['load']:.2f}  {mode} gpur {fmt(t['gpur'])} gpud {fmt(t['gpud'])} "
              f"(feasible {t['n_feas']}, best miss {t['best_miss']:.3f}) | main gpur {fmt(a.get('gpur'))} gpud {fmt(a.get('gpud'))}")
        for m, c in clocks.items(): w(f"  {m}: {c}")
