import collections, glob, json, os, sys
import numpy as np
from scipy.stats import spearmanr

R = os.path.join(os.path.dirname(__file__), "results")


def cell_summary(rs, alone):
    best = min(r["miss"] for r in rs)
    ok = [r for r in rs if r["miss"] <= best + 0.005 and r["miss"] <= 0.02 and r.get("ct_p99") is not None]
    out = dict(best_miss=best, feasible=len(ok), alone_p99=alone.get("ct_p99"), alone_miss=alone.get("ct_miss"))
    if not ok: return out
    greedy = min(rs, key=lambda r: (round(r["miss"], 3), r["p95"] or 1e9))
    pol = min(ok, key=lambda r: (r["ct_p99"], r["ct_miss"]))
    p99 = [r["ct_p99"] for r in ok]
    rho = lambda f: spearmanr([f(r) for r in ok], p99)[0] if len({f(r) for r in ok}) > 1 else None
    out.update(greedy=greedy["cfg"], polite=pol["cfg"], greedy_p99=greedy.get("ct_p99"), polite_p99=pol["ct_p99"],
               greedy_ctmiss=greedy.get("ct_miss"), polite_ctmiss=pol["ct_miss"], p99_range=[min(p99), max(p99)],
               ctmiss_range=[min(r["ct_miss"] for r in ok), max(r["ct_miss"] for r in ok)],
               rho_depth=rho(lambda r: r["depth"]), rho_workers=rho(lambda r: r["workers"]))
    return out


if __name__ == "__main__":
    models = sys.argv[1:] or sorted(os.path.basename(f)[8:-6] for f in glob.glob(f"{R}/charac3_*.jsonl"))
    res = {}
    for m in models:
        rows = [json.loads(l) for l in open(f"{R}/charac3_{m}.jsonl")]
        alone = {r["cond"]: r for r in rows if r["cfg"] == "alone"}
        cells = collections.defaultdict(list)
        for r in rows:
            if r["cfg"] != "alone": cells[(r["cond"], r["load"])].append(r)
        res[m] = {f"{c}@{l}": cell_summary(rs, alone[c]) for (c, l), rs in sorted(cells.items())}
        print(f"== {m}  alone p99:", {c: round(a.get("ct_p99") or 0, 1) for c, a in alone.items()})
        for k, h in res[m].items():
            if not h["feasible"]: print(f"  {k:13s} no config meets the SLO (best miss {h['best_miss']:.2f})"); continue
            print(f"  {k:13s} feasible {h['feasible']:2d}  co-tenant p99 {h['p99_range'][0]:.1f}-{h['p99_range'][1]:.1f} ms"
                  f"  miss {h['ctmiss_range'][0]:.3f}-{h['ctmiss_range'][1]:.3f}  greedy {h['greedy']} {h['greedy_p99'] or 0:.1f}"
                  f"  polite {h['polite']} {h['polite_p99']:.1f}  rho(d) {h['rho_depth'] if h['rho_depth'] is None else round(h['rho_depth'], 2)}"
                  f"  rho(k) {h['rho_workers'] if h['rho_workers'] is None else round(h['rho_workers'], 2)}")
    json.dump(res, open(f"{R}/charac3_summary.json", "w"), indent=1)
