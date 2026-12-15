import argparse, collections, glob, json, os
import numpy as np
from scipy import stats
from analyze_yield_cells import paired, holm, TASK, TEL
from analyze_c019 import sign_p, verdict, TIE

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
ARMS = ("typed", "yield2", "nowait", "shift2")
KEYS = ("ct_p99", "ct_miss", "miss", "p99", "gated", "forced", "qforced", "wait_s", "submitted", "predict", "react", "off",
        "nw_predict", "nw_react", "yield_share")


def cells_a(rows):
    alone = {(r["model"], r["cotenant"]): r["ct_p99"] for r in rows if r["arm"] == "alone"}
    g = collections.defaultdict(list)
    for r in rows:
        if r["load"] is not None and r["arm"] in ARMS: g[(r["model"], r["cotenant"], r["load"], r["arm"])].append(r)
    out = {}
    for (m, ct, L, arm), rs in g.items():
        mean = lambda k: float(np.mean([r[k] for r in rs if r.get(k) is not None])) if any(r.get(k) is not None for r in rs) else None
        v = {k: mean(k) for k in KEYS + TEL}
        sub = [r for r in rs if r.get("submitted")]
        v.update(n=len(rs), ct_p99_ms=v["ct_p99"], ct_p99=v["ct_p99"] / alone[(m, ct)], miss_max=max(r["miss"] for r in rs),
                 alone_ms=alone[(m, ct)],
                 waited_share=float(np.mean([r["gated"] / r["submitted"] for r in sub])) if sub else None,
                 wait_ms_per_sub=float(np.mean([1e3 * r["wait_s"] / r["submitted"] for r in sub])) if sub else None,
                 forced_share=float(np.mean([r["forced"] / r["submitted"] for r in sub])) if sub else None,
                 qforced_share=float(np.mean([r.get("qforced", 0) / r["submitted"] for r in sub])) if sub else None,
                 yield_mode_share=float(np.mean([(r.get("predict", 0) + r.get("react", 0)) / r["submitted"] for r in sub])) if sub else None,
                 react_share=float(np.mean([r.get("react", 0) / r["submitted"] for r in sub])) if sub else None,
                 nw_share=float(np.mean([(r.get("nw_predict", 0) + r.get("nw_react", 0)) / r["submitted"] for r in sub])) if sub else None)
        out[(m, ct, L, arm)] = v
    return out


def tdiff(C, a, b, m, sel=lambda k: True):
    ks = sorted({k[:3] for k in C if k[3] == a and sel(k)} & {k[:3] for k in C if k[3] == b and sel(k)})
    d = np.array([C[k + (a,)][m] - C[k + (b,)][m] for k in ks if C[k + (a,)][m] is not None and C[k + (b,)][m] is not None])
    if len(d) < 2: return None
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return dict(mean_diff=float(d.mean()), ci95=[float(d.mean() - h), float(d.mean() + h)], n=int(len(d)))


def contrast(C, a, b, m="ct_p99", sel=lambda k: True):
    p = paired(C, a, b, m, sel)
    if p: p.update(tdiff(C, a, b, m, sel) or {})
    return p


def part_a(files):
    rows = [json.loads(l) for f in files for l in open(f)]
    if not rows: return None
    C = cells_a(rows); S = {}
    PRI = {"A1_yield2_vs_nowait": ("yield2", "nowait"), "A2_yield2_vs_shift2": ("yield2", "shift2")}
    SEC = {"nowait_vs_typed": ("nowait", "typed"), "yield2_vs_typed": ("yield2", "typed"), "shift2_vs_nowait": ("shift2", "nowait")}
    for name, fam in (("primary", PRI), ("secondary", SEC)):
        d = {k: contrast(C, x, y) for k, (x, y) in fam.items()}
        ok = [k for k in d if d[k]]
        for k, p in zip(ok, holm([d[k]["p"] for k in ok])): d[k]["p_holm"] = p
        S[name] = d
    mean_arm = lambda arm, q: (float(np.mean([v[q] for k, v in C.items() if k[3] == arm and v[q] is not None]))
                               if any(k[3] == arm and v[q] is not None for k, v in C.items()) else None)
    t, nw, y2 = (mean_arm(a, "ct_p99") for a in ("typed", "nowait", "yield2"))
    if None not in (t, nw, y2):
        S["decomposition"] = dict(typed=t, nowait=nw, yield2=y2, total=t - y2, config_and_path=t - nw, waits=nw - y2)
    per_arm_miss = {arm: [v["miss"] for k, v in C.items() if k[3] == arm] for arm in ARMS}
    S["service"] = dict(
        yield2_vs_nowait_miss=paired(C, "yield2", "nowait", "miss"), nowait_vs_typed_miss=paired(C, "nowait", "typed", "miss"),
        yield2_vs_typed_miss=paired(C, "yield2", "typed", "miss"), shift2_vs_yield2_miss=paired(C, "shift2", "yield2", "miss"),
        **{f"cells_miss_le_0.02_{arm}": [int(sum(x <= 0.02 for x in v)), len(v)] for arm, v in per_arm_miss.items()},
        **{f"max_cell_miss_{arm}": (max(((v["miss"], "|".join(map(str, k[:3]))) for k, v in C.items() if k[3] == arm), default=None))
           for arm in ARMS})
    ALL = PRI | SEC
    S["per_load"] = {str(L): {k: contrast(C, x, y, sel=lambda c, L=L: c[2] == L) for k, (x, y) in ALL.items()}
                     for L in sorted({k[2] for k in C})}
    S["per_cotenant"] = {ct: {k: contrast(C, x, y, sel=lambda c, ct=ct: c[1] == ct) for k, (x, y) in ALL.items()}
                         for ct in sorted({k[1] for k in C})}
    S["per_task"] = {tk: {k: contrast(C, x, y, sel=lambda c, tk=tk: TASK[c[0]] == tk) for k, (x, y) in ALL.items()}
                     for tk in ("det", "seg", "cls")}
    S["per_arm"] = {arm: {q: mean_arm(arm, q) for q in ("ct_p99", "ct_p99_ms", "ct_miss", "miss", "p99", "waited_share",
                                                         "wait_ms_per_sub", "forced_share", "qforced_share", "yield_share",
                                                         "yield_mode_share", "react_share", "nw_share", "alone_ms") + TEL}
                    for arm in ARMS if any(k[3] == arm for k in C)}
    wpw = {}
    for arm in ARMS:
        rs = [r for r in rows if r["arm"] == arm and r.get("gated")]
        wpw[arm] = float(np.mean([1e3 * r["wait_s"] / r["gated"] for r in rs])) if rs else None
    S["wait_ms_per_waiting_submission"] = wpw
    S["cells"] = {"|".join(map(str, k)): v for k, v in sorted(C.items(), key=lambda kv: str(kv[0]))}
    return S


def metric(cond, r):
    return r.get("ct_gpu_rate") if cond == "be32" else r.get("ct_p99")


def gap_of(cond, vr, vd):
    if vr is None or vd is None: return None
    return vd / vr - 1 if cond == "be32" else vr / vd - 1


def cls(g):
    return "gpud" if g > TIE else "gpur" if g < -TIE else "tie"


def part_b(files, frozen):
    rows = [json.loads(l) for f in files for l in open(f)]
    if not rows: return None
    F = json.load(open(frozen))
    loadkey = lambda cond, m, L: next((k for k in F[cond][m] if abs(float(k) - L) < 1e-9), None)
    meas = {}
    for r in rows:
        if r["cfg"] == "alone": continue
        meas[(r["model"], r["cond"], r["block"], loadkey(r["cond"], r["model"], r["load"]), r["cfg"])] = r
    blocks = sorted({r["block"] for r in rows if r["cfg"] != "alone"})
    S = {"blocks": blocks}
    for s in ("S1", "S2"):
        res = {}
        for cond, expected in (("be32", "gpur"), ("per16", "gpud")):
            cellres = {}
            for m, byload in sorted(F.get(cond, {}).items()):
                for L, sel in sorted(byload.items()):
                    if s not in sel: continue
                    pr, pdk = sel[s]["gpur"], sel[s]["gpud"]
                    gb, ob, miss_r, miss_d, pos = [], [], [], [], []
                    for b in blocks:
                        xr, xd = meas.get((m, cond, b, L, pr)), meas.get((m, cond, b, L, pdk))
                        if not xr or not xd: continue
                        g = gap_of(cond, metric(cond, xr), metric(cond, xd))
                        if g is None: continue
                        gb.append(g); ob.append("gpur_first" if xr["order"] < xd["order"] else "gpud_first")
                        miss_r.append(xr["miss"]); miss_d.append(xd["miss"]); pos.append(xr["position"])
                    if not gb: cellres[f"{m}|{L}"] = None; continue
                    g = float(np.mean(gb)); k = sum((x < 0) if expected == "gpur" else (x > 0) for x in gb)
                    cellres[f"{m}|{L}"] = dict(
                        gpur=pr, gpud=pdk, sel_gap=sel[s]["sel_gap"], gap=g, cls=cls(g), gap_blocks=gb, n_blocks=len(gb),
                        blocks_side_direction=int(k), p_blocks_side=sign_p(k, len(gb)),
                        miss_gpur=float(np.mean(miss_r)), miss_gpud=float(np.mean(miss_d)),
                        both_feasible=bool(np.mean(miss_r) <= 0.02 and np.mean(miss_d) <= 0.02),
                        order=ob, position=pos)
            ok = {k: v for k, v in cellres.items() if v}
            n = collections.Counter(v["cls"] for v in ok.values())
            nf = collections.Counter(v["cls"] for v in ok.values() if v["both_feasible"])
            opp = "gpud" if expected == "gpur" else "gpur"; nt = n["gpur"] + n["gpud"]
            sgn = (lambda g: -g) if expected == "gpur" else (lambda g: g)
            by_order = collections.defaultdict(list); by_pos = collections.defaultdict(list)
            for v in ok.values():
                for g, o, p in zip(v["gap_blocks"], v["order"], v["position"]): by_order[o].append(sgn(g)); by_pos[p].append(sgn(g))
            res[cond] = dict(
                expected=expected, counts=dict(n), counts_both_feasible=dict(nf), n_cells=len(ok),
                p_expected=sign_p(n[expected], nt), p_opposite=sign_p(n[opp], nt),
                cells_blocks_ge5_of6=int(sum(v["blocks_side_direction"] >= 5 for v in ok.values() if v["n_blocks"] == 6)),
                mean_sel_gap_side=float(np.mean([sgn(v["sel_gap"]) for v in ok.values()])) if ok else None,
                mean_frozen_gap_side=float(np.mean([sgn(v["gap"]) for v in ok.values()])) if ok else None,
                gap_side_by_order={o: float(np.mean(x)) for o, x in by_order.items()},
                gap_side_by_position={str(p): float(np.mean(x)) for p, x in by_pos.items()},
                cells=cellres)
        S[s] = res
    exp = holm([S["S1"]["be32"]["p_expected"], S["S1"]["per16"]["p_expected"]])
    opp = holm([S["S1"]["be32"]["p_opposite"], S["S1"]["per16"]["p_opposite"]])
    S["primary"] = {
        "B1_be32": dict(counts=S["S1"]["be32"]["counts"], p_holm_expected=exp[0], p_holm_opposite=opp[0],
                        verdict=verdict(collections.Counter(S["S1"]["be32"]["counts"]), "gpur", exp[0], opp[0])),
        "B2_per16": dict(counts=S["S1"]["per16"]["counts"], p_holm_expected=exp[1], p_holm_opposite=opp[1],
                         verdict=verdict(collections.Counter(S["S1"]["per16"]["counts"]), "gpud", exp[1], opp[1]))}
    S["secondary_S2"] = {c: dict(counts=S["S2"][c]["counts"], p_expected=S["S2"][c]["p_expected"],
                                 p_opposite=S["S2"][c]["p_opposite"]) for c in ("be32", "per16")}
    alone = collections.defaultdict(list)
    for r in rows:
        if r["cfg"] == "alone": alone[(r["model"], r["cond"])].append(r.get("ct_gpu_rate") if r["cond"] == "be32" else r.get("ct_p99"))
    S["alone"] = {f"{m}|{c}": dict(mean=float(np.mean([x for x in v if x is not None])), min=min(x for x in v if x is not None),
                                   max=max(x for x in v if x is not None), n=len(v)) for (m, c), v in sorted(alone.items())}
    S["governors"] = sorted({r.get("governor") for r in rows if r["cfg"] == "alone"}, key=str)
    return S


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", nargs="*", default=None); ap.add_argument("--b", nargs="*", default=None)
    ap.add_argument("--frozen", default=f"{R}/r21b_frozen.json"); ap.add_argument("--tag", default="")
    ap.add_argument("--outdir", default=R)
    a = ap.parse_args()
    fa = a.a if a.a is not None else sorted(glob.glob(f"{R}/r21a_cells_*.jsonl"))
    fb = a.b if a.b is not None else sorted(glob.glob(f"{R}/r21b_frozen_*.jsonl"))
    SA = part_a(fa)
    if SA:
        json.dump(SA, open(f"{a.outdir}/r21a_summary{a.tag}.json", "w"), indent=1)
        for name in ("primary", "secondary"):
            for k, v in SA[name].items(): print("A", name, k, json.dumps(v))
        print("A decomposition", json.dumps(SA.get("decomposition")))
        print("A service", json.dumps(SA["service"]))
        print("A per load", json.dumps({L: {k: (v and round(v["mean_a"], 3), v and round(v["mean_b"], 3)) for k, v in d.items()}
                                         for L, d in SA["per_load"].items()}))
        for arm, v in SA["per_arm"].items(): print("A", arm, {q: (round(x, 4) if x is not None else None) for q, x in v.items()})
        print("A wait ms per waiting submission", json.dumps(SA["wait_ms_per_waiting_submission"]))
    SB = part_b(fb, a.frozen)
    if SB:
        json.dump(SB, open(f"{a.outdir}/r21b_summary{a.tag}.json", "w"), indent=1)
        print("B primary", json.dumps(SB["primary"]))
        print("B secondary S2", json.dumps(SB["secondary_S2"]))
        for s in ("S1", "S2"):
            for c in ("be32", "per16"):
                v = SB[s][c]
                print("B", s, c, {k: v[k] for k in ("counts", "counts_both_feasible", "n_cells", "cells_blocks_ge5_of6",
                                                    "mean_sel_gap_side", "mean_frozen_gap_side", "gap_side_by_order",
                                                    "gap_side_by_position")})
                for ck, cv in v["cells"].items():
                    if cv: print("   ", ck, cv["gpur"], cv["gpud"], "sel %+.3f frozen %+.3f" % (cv["sel_gap"], cv["gap"]), cv["cls"],
                                 "%d/%d" % (cv["blocks_side_direction"], cv["n_blocks"]),
                                 "miss %.3f %.3f" % (cv["miss_gpur"], cv["miss_gpud"]))
        print("B governors", SB["governors"])
