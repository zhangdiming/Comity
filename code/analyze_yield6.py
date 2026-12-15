import collections, glob, json, os, sys
import numpy as np
from analyze_yield_cells import paired, holm, DEV_MODELS, TASK, TEL

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
FILES = sys.argv[1:] or sorted(glob.glob(f"{R}/yield6_cells_*.jsonl"))
ARMS = ("typed", "oracle", "yield", "yield2", "aimd", "mps-eq", "mps-low")
KEYS = ("ct_p99", "ct_miss", "miss", "p99", "gated", "forced", "qforced", "wait_s", "submitted", "predict", "react", "off",
        "aimd", "aimd_r", "aimd_slowed", "yield_share")


def cells(rows):
    alone = {(r["model"], r["cotenant"]): r["ct_p99"] for r in rows if r["arm"] == "alone"}
    alone_mps = collections.defaultdict(list)
    for r in rows:
        if r["arm"] == "alone-mps": alone_mps[(r["model"], r["cotenant"])].append(r["ct_p99"])
    g = collections.defaultdict(list)
    for r in rows:
        if r["load"] is not None and r["arm"] in ARMS: g[(r["model"], r["cotenant"], r["load"], r["arm"])].append(r)
    out = {}
    for (m, ct, L, arm), rs in g.items():
        mean = lambda k: float(np.mean([r[k] for r in rs if r.get(k) is not None])) if any(r.get(k) is not None for r in rs) else None
        v = {k: mean(k) for k in KEYS + TEL}
        v.update(n=len(rs), ct_p99_ms=v["ct_p99"], ct_p99=v["ct_p99"] / alone[(m, ct)], miss_max=max(r["miss"] for r in rs),
                 alone_ms=alone[(m, ct)], alone_mps_ms=float(np.mean(alone_mps[(m, ct)])) if alone_mps[(m, ct)] else None)
        out[(m, ct, L, arm)] = v
    return out


if __name__ == "__main__":
    rows = [json.loads(l) for f in FILES for l in open(f)]
    C = cells(rows); S = {}
    PRI = {"P1_yield2_vs_aimd": ("yield2", "aimd"), "P2_yield2_vs_mps_low": ("yield2", "mps-low")}
    SEC = {"yield2_vs_typed": ("yield2", "typed"), "aimd_vs_typed": ("aimd", "typed"), "mps_low_vs_typed": ("mps-low", "typed"),
           "mps_low_vs_mps_eq": ("mps-low", "mps-eq"), "yield2_vs_yield": ("yield2", "yield")}
    for name, fam in (("primary", PRI), ("secondary", SEC)):
        d = {k: paired(C, x, y, "ct_p99") for k, (x, y) in fam.items()}
        ok = [k for k in d if d[k]]
        for k, p in zip(ok, holm([d[k]["p"] for k in ok])): d[k]["p_holm"] = p
        S[name] = d
    S["y1_primary_this_session"] = paired(C, "yield", "typed", "ct_p99")
    per_arm_miss = {arm: [v["miss"] for k, v in C.items() if k[3] == arm] for arm in ARMS}
    S["service"] = dict(
        yield2_vs_yield_miss=paired(C, "yield2", "yield", "miss"), yield2_vs_typed_miss=paired(C, "yield2", "typed", "miss"),
        yield2_vs_oracle_miss=paired(C, "yield2", "oracle", "miss"), aimd_vs_typed_miss=paired(C, "aimd", "typed", "miss"),
        mps_low_vs_typed_miss=paired(C, "mps-low", "typed", "miss"),
        criterion_yield2_minus_typed=(float(np.mean(per_arm_miss["yield2"]) - np.mean(per_arm_miss["typed"]))
                                      if per_arm_miss["yield2"] and per_arm_miss["typed"] else None),
        **{f"cells_miss_le_0.02_{arm}": [int(sum(x <= 0.02 for x in v)), len(v)] for arm, v in per_arm_miss.items()},
        **{f"max_cell_miss_{arm}": (max(((v["miss"], "|".join(map(str, k[:3]))) for k, v in C.items() if k[3] == arm), default=None))
           for arm in ARMS})
    ALL = PRI | SEC | {"yield_vs_typed": ("yield", "typed"), "aimd_vs_mps_low": ("aimd", "mps-low")}
    S["per_cotenant"] = {ct: {k: paired(C, x, y, "ct_p99", lambda c, ct=ct: c[1] == ct) for k, (x, y) in ALL.items()}
                         for ct in sorted({k[1] for k in C})}
    S["per_task"] = {t: {k: paired(C, x, y, "ct_p99", lambda c, t=t: TASK[c[0]] == t) for k, (x, y) in ALL.items()}
                     for t in ("det", "seg", "cls")}
    S["heldout_models"] = {k: paired(C, x, y, "ct_p99", lambda c: c[0] not in DEV_MODELS) for k, (x, y) in ALL.items()}
    S["dev_models"] = {k: paired(C, x, y, "ct_p99", lambda c: c[0] in DEV_MODELS) for k, (x, y) in ALL.items()}
    S["per_arm"] = {arm: {q: (float(np.mean([v[q] for k, v in C.items() if k[3] == arm and v[q] is not None]))
                              if any(k[3] == arm and v[q] is not None for k, v in C.items()) else None)
                          for q in ("ct_p99", "ct_p99_ms", "ct_miss", "miss", "p99", "gated", "forced", "qforced", "wait_s",
                                    "aimd_r", "aimd_slowed", "yield_share", "alone_ms", "alone_mps_ms") + TEL}
                    for arm in ARMS if any(k[3] == arm for k in C)}
    S["cells"] = {"|".join(map(str, k)): v for k, v in sorted(C.items(), key=lambda kv: str(kv[0]))}
    json.dump(S, open(f"{R}/yield6_summary.json", "w"), indent=1)
    print(f"{'model':18s} {'co-tenant':9s} {'load':>4s} " + " ".join(f"{a:>15s}" for a in ARMS))
    for k in sorted({k[:3] for k in C}):
        cell = lambda a: C.get(k + (a,))
        print(f"{k[0]:18s} {k[1]:9s} {k[2]:4.2f} " + " ".join(
            f"{cell(a)['ct_p99']:5.2f} m{cell(a)['miss']:6.3f} " if cell(a) else f"{'-':>15s}" for a in ARMS))
    for name in ("primary", "secondary"):
        for k, v in S[name].items(): print(name, k, json.dumps(v))
    print("y1 primary this session", json.dumps(S["y1_primary_this_session"]))
    print("service", json.dumps(S["service"]))
    print("per task", json.dumps(S["per_task"]))
    for arm, v in S["per_arm"].items(): print(arm, {q: (round(x, 4) if x is not None else None) for q, x in v.items()})
