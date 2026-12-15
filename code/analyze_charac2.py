import collections, glob, json, os, sys
import numpy as np

R = os.path.join(os.path.dirname(__file__), "results")


def load(model):
    rows = [json.loads(l) for l in open(f"{R}/charac2_{model}.jsonl")]
    alone = {r["cond"]: r for r in rows if r["cfg"] == "alone"}
    return [r for r in rows if r["cfg"] != "alone"], alone


def ctn(r, alone, cond, kind):
    a = alone.get(cond, {}).get(f"ct_{kind}_rate")
    return r[f"ct_{kind}_rate"] / a if a and r.get(f"ct_{kind}_rate") is not None else None


def score(r, alone):
    xs = [x for x in (ctn(r, alone, r["cond"], "cpu"), ctn(r, alone, r["cond"], "gpu")) if x is not None]
    return float(np.mean(xs)) if xs else None


def e1(rows, alone, g_own):
    out = []
    for r in rows:
        if r["cond"] != "gpu1" or r["workers"] not in (3, 5): continue
        x = ctn(r, alone, "gpu1", "gpu")
        if x is None: continue
        out.append(dict(load=r["load"], placement=r["placement"], k=r["workers"], d=r["depth"], own_thr=r["thr"],
                        own_miss=r["miss"], ct=x, U=r["thr"] * g_own.get(r["placement"], 0) + x))
    return sorted(out, key=lambda z: (z["load"], z["placement"], z["k"], z["d"]))


def headroom(rows, alone):
    cells = collections.defaultdict(list)
    for r in rows: cells[(r["cond"], r["load"])].append(r)
    out = []
    for (cond, load), rs in sorted(cells.items()):
        best = min(r["miss"] for r in rs)
        ok = [r for r in rs if r["miss"] <= best + 0.005 and r["miss"] <= 0.02]
        if not ok: out.append(dict(cond=cond, load=load, feasible=0, best_miss=best)); continue
        greedy = min(rs, key=lambda r: (round(r["miss"], 3), r["p95"] or 1e9))
        if cond == "nominal":
            e = lambda r: r["power_w"] / max(r["thr"], 1e-6) * 1e3
            pol = min(ok, key=e)
            out.append(dict(cond=cond, load=load, feasible=len(ok), best_miss=best, greedy=greedy["cfg"], polite=pol["cfg"],
                            mj_greedy=e(greedy), mj_polite=e(pol), mj_range=[min(map(e, ok)), max(map(e, ok))]))
            continue
        pol = max(ok, key=lambda r: score(r, alone) or -1)
        sc = [score(r, alone) for r in ok]
        out.append(dict(cond=cond, load=load, feasible=len(ok), best_miss=best, greedy=greedy["cfg"], polite=pol["cfg"],
                        ct_greedy=score(greedy, alone), ct_polite=score(pol, alone), ct_range=[min(sc), max(sc)],
                        own_miss_greedy=greedy["miss"], own_miss_polite=pol["miss"]))
    return out


def e3(rows):
    out = []
    for r in rows:
        if r["cond"] != "cpu4" or r["thr"] < 1: continue
        out.append(dict(load=r["load"], placement=r["placement"], k=r["workers"], d=r["depth"], miss=r["miss"],
                        cpu_ms_req=r["cpu_own"] / r["thr"] * 1e3, ncsw_req=r["nvcsw_s"] / r["thr"]))
    return out


if __name__ == "__main__":
    models = sys.argv[1:] or sorted(os.path.basename(f)[8:-6] for f in glob.glob(f"{R}/charac2_*.jsonl"))
    res = {}
    for m in models:
        rows, alone = load(m)
        nom = [r for r in rows if r["cond"] == "nominal" and r["thr"] > 1]
        g_own = {p: float(np.median([r["gpu_load"] / r["thr"] for r in nom if r["placement"] == p])) for p in {r["placement"] for r in nom}}
        res[m] = dict(alone={k: {f: v.get(f) for f in ("ct_cpu_rate", "ct_gpu_rate", "power_w")} for k, v in alone.items()},
                      g_own=g_own, e1=e1(rows, alone, g_own), headroom=headroom(rows, alone), e3=e3(rows))
        print(f"== {m}  alone:", {k: (round(v['ct_cpu_rate'] or 0, 1), round(v['ct_gpu_rate'] or 0, 1)) for k, v in res[m]["alone"].items()})
        for h in res[m]["headroom"]:
            if "ct_greedy" in h:
                print(f"  {h['cond']:9s} load {h['load']}: feasible {h['feasible']:2d}  greedy {h['greedy']:12s} ct {h['ct_greedy']:.2f}"
                      f"  polite {h['polite']:12s} ct {h['ct_polite']:.2f}  range {h['ct_range'][0]:.2f}-{h['ct_range'][1]:.2f}")
            elif "mj_greedy" in h:
                print(f"  {h['cond']:9s} load {h['load']}: feasible {h['feasible']:2d}  greedy {h['greedy']:12s} {h['mj_greedy']:.0f} mJ"
                      f"  polite {h['polite']:12s} {h['mj_polite']:.0f} mJ")
            else:
                print(f"  {h['cond']:9s} load {h['load']}: no config meets the SLO (best miss {h['best_miss']:.2f})")
    json.dump(res, open(f"{R}/charac2_summary.json", "w"), indent=1)
