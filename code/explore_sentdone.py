import collections, glob, json, os
import analyze_c019 as A
import analyze_pm as PM
import paper_figures as PF

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results")
TIE = 0.01
FAMILIES = ("charac", "charac2", "charac3", "charac4", "charac5", "charac6", "charac7", "charac_pm15W", "charac_pm15Wrs")


def bad(r):
    return r.get("cfg") != "alone" and "sent" in r and "done" in r and r["sent"] != r["done"]


def load_all(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def load_clean(p):
    return [r for r in load_all(p) if not bad(r)]


def family(path):
    base = os.path.basename(path)[:-len(".jsonl")]
    for f in sorted(FAMILIES, key=len, reverse=True):
        if base.startswith(f + "_") and base[len(f) + 1:] in A.MODELS + ["yolov8s", "yolo11s"]: return f
    return None


def klass(v, metric_thr):

    if v.get("gpur") is None or v.get("gpud") is None:
        return ("gpur only" if v.get("gpur") is not None else "gpud only" if v.get("gpud") is not None else "neither"), 0
    gap = v["gpud"] / v["gpur"] - 1 if metric_thr else v["gpur"] / v["gpud"] - 1
    return ("gpud" if gap > TIE else "gpur" if gap < -TIE else "tie"), (gap > 0) - (gap < 0)


def klass_gap(v, metric_thr):
    if v.get("gpur") is None or v.get("gpud") is None: return None
    return v["gpud"] / v["gpur"] - 1 if metric_thr else v["gpur"] / v["gpud"] - 1


def pm_cells(loader, mode):
    main, pm = [], []
    for m in PM.MODELS:
        base = loader(f"{R}/charac2_{m}.jsonl") + loader(f"{R}/charac3_{m}.jsonl")
        rows = loader(f"{R}/charac_pm{mode}_{m}.jsonl")
        if not rows: continue
        for rs, dst in ((base, main), (rows, pm)):
            alone = {r["cond"]: r for r in rs if r["cfg"] == "alone"}
            for (cond, L), cell in sorted(PM.cells(rs).items()):
                if cond in ("gpu1", "lat_gpu"): dst.append(dict(model=m, cond=cond, load=L, **PM.best(cell, alone[cond], cond)))
    key = lambda t: (t["model"], t["cond"], t["load"]); by = {key(t): t for t in pm}
    pairs = [(a, by[key(a)]) for a in main if key(a) in by and None not in (a["gpur"], a["gpud"], by[key(a)]["gpur"], by[key(a)]["gpud"])]
    same = sum((a["gpur"] > a["gpud"]) == (b["gpur"] > b["gpud"]) for a, b in pairs)
    return dict(same_direction=same, both_feasible_in_both=len(pairs))


def c019(loader):
    rows = sum((loader(p) for p in sorted(glob.glob(f"{R}/charac7_*.jsonl"))), [])
    out = {}
    for h, cond, exp in (("H1", "be16", "gpur"), ("H2", "per32", "gpud")):
        n = A.count(A.cells(rows, cond, "thr" if cond == "be16" else "ct_p99")); nt = n["gpud"] + n["gpur"]
        opp = "gpud" if exp == "gpur" else "gpur"
        out[h] = dict(cond=cond, k=n[exp], k_opp=n[opp], n=nt, ties=n["tie"], p_exp=A.sign_p(n[exp], nt),
                      p_opp=A.sign_p(n[opp], nt))
    adj = A.holm([out[h]["p_exp"] for h in out] + [out[h]["p_opp"] for h in out])
    for i, h in enumerate(out): out[h]["p_exp_holm"] = adj[i]; out[h]["p_opp_holm"] = adj[i + len(out)]
    return out, rows


if __name__ == "__main__":
    res = {"note": "exploratory, not in any plan, run after the registered analyses; raw records unchanged"}


    fam = collections.defaultdict(lambda: dict(records=0, affected=0, diffs=collections.Counter(), examples=[]))
    for p in sorted(glob.glob(f"{R}/charac*.jsonl")):
        f = family(p)
        if f is None: continue
        for r in load_all(p):
            if r.get("cfg") == "alone" or "sent" not in r: continue
            d = fam[f]; d["records"] += 1
            if bad(r):
                d["affected"] += 1; d["diffs"][r["done"] - r["sent"]] += 1
                if len(d["examples"]) < 3:
                    d["examples"].append(dict(file=os.path.basename(p), cond=r["cond"], load=r["load"], cfg=r["cfg"],
                                              sent=r["sent"], done=r["done"]))

    feasible_affected = []
    for p in sorted(glob.glob(f"{R}/charac*.jsonl")):
        if family(p) is None: continue
        by = collections.defaultdict(list)
        for r in load_all(p):
            if r.get("cfg") != "alone" and "sent" in r: by[(r["cond"], r.get("load"))].append(r)
        for rs in by.values():
            best = min(r["miss"] for r in rs)
            feasible_affected += [(os.path.basename(p), r["cond"], r.get("load"), r["cfg"]) for r in rs
                                  if bad(r) and r["miss"] <= best + 0.005 and r["miss"] <= 0.02]
    tot = dict(records=sum(d["records"] for d in fam.values()), affected=sum(d["affected"] for d in fam.values()),
               affected_feasible=len(feasible_affected), affected_feasible_list=feasible_affected)
    alld = [k for d in fam.values() for k in d["diffs"]]
    tot.update(diff_min=min(alld), diff_max=max(alld))
    res["affected"] = {f: dict(records=d["records"], affected=d["affected"], done_minus_sent=dict(sorted(d["diffs"].items())),
                               examples=d["examples"]) for f, d in sorted(fam.items())}
    res["affected_total"] = tot
    print("== records with sent != done (per characterization family)")
    for f, d in res["affected"].items():
        print(f"  {f:15s} {d['affected']:3d} / {d['records']:5d}   done - sent: {d['done_minus_sent']}")
    print(f"  total {tot['affected']} / {tot['records']} ({100 * tot['affected'] / tot['records']:.2f}%), "
          f"done - sent from {tot['diff_min']} to {tot['diff_max']}; feasible in their cell: {tot['affected_feasible']}")


    PF._load = load_all; T_all = PF.reversal_table()
    PF._load = load_clean; T_cln = PF.reversal_table()
    changed = []
    for k in sorted(T_all, key=str):
        thr = k[0] in PF.BE
        (ca, sa), (cc, sc) = klass(T_all[k], thr), klass(T_cln.get(k, {}), thr)
        if ca != cc or sa != sc:
            changed.append(dict(source="Fig. 2", cond=k[0], clock=k[1], model=k[2], load=k[3], before=[ca, sa], after=[cc, sc],
                                gpur=[T_all[k].get("gpur"), T_cln[k].get("gpur")], gpud=[T_all[k].get("gpud"), T_cln[k].get("gpud")]))
    n_fig2 = len(T_all)
    dg = [abs(klass_gap(T_all[k], k[0] in PF.BE) - klass_gap(T_cln[k], k[0] in PF.BE)) for k in T_all
          if klass_gap(T_all[k], k[0] in PF.BE) is not None and klass_gap(T_cln.get(k, {}), k[0] in PF.BE) is not None]
    gaps_moved = sum(d > 1e-12 for d in dg)
    _, rows_all = c019(load_all); _, rows_cln = c019(load_clean)
    n_c7 = 0
    for cond in ("be32", "be16", "per16", "per32"):
        metric = "thr" if cond.startswith("be") else "ct_p99"
        ca_, cc_ = A.cells(rows_all, cond, metric), A.cells(rows_cln, cond, metric)
        for k, v in ca_.items():
            n_c7 += 1; w = cc_.get(k, "neither")
            a = (v, 0) if isinstance(v, str) else (("gpud" if v[0] > TIE else "gpur" if v[0] < -TIE else "tie"), (v[0] > 0) - (v[0] < 0))
            b = (w, 0) if isinstance(w, str) else (("gpud" if w[0] > TIE else "gpur" if w[0] < -TIE else "tie"), (w[0] > 0) - (w[0] < 0))
            if a != b: changed.append(dict(source="precision swap", cond=cond, model=k[0], load=k[1], before=list(a), after=list(b)))
    res["cells"] = dict(fig2_cells=n_fig2, precision_swap_cells=n_c7, changed=changed,
                        fig2_gaps_moved=gaps_moved, fig2_max_abs_gap_change=max(dg))
    print(f"\n== cells whose class or sign changes without the affected records: {len(changed)} of {n_fig2} (Fig. 2) "
          f"+ {n_c7} (precision swap)")
    for c in changed: print("  ", c)
    print(f"   Fig. 2 cells whose gap moves at all: {gaps_moved}, largest change {100 * max(dg):.2f} points")


    def main_counts(T):
        out = {}
        for cond, thr in (("gpu1", True), ("lat_gpu", False)):
            cs = [v for k, v in T.items() if k[0] == cond and k[1] == "maxn"]
            cl = collections.Counter(klass(v, thr)[0] for v in cs)
            strict = sum((v["gpur"] > v["gpud"]) if thr else (v["gpud"] < v["gpur"]) for v in cs
                         if v.get("gpur") is not None and v.get("gpud") is not None)
            both = sum(v.get("gpur") is not None and v.get("gpud") is not None for v in cs)
            out[cond] = dict(classes=dict(cl), strict_named_better=strict, both_feasible=both)
        return out
    rep = {}
    for tag, T, loader in (("all records", T_all, load_all), ("without affected", T_cln, load_clean)):
        c19, _ = c019(loader)
        rep[tag] = dict(main=main_counts(T), pm15W=pm_cells(loader, "15W"), pm15Wrs=pm_cells(loader, "15Wrs"), precision_swap=c19)
    res["counts"] = rep
    print("\n== reported counts                      all records | without affected")
    a, b = rep["all records"], rep["without affected"]
    g = lambda d: f"gpur {d['main']['gpu1']['strict_named_better']}/{d['main']['gpu1']['both_feasible']} " \
                  f"(gpud infeasible {d['main']['gpu1']['classes'].get('gpur only', 0)})"
    print(f"  gpu1 (best-effort):  {g(a)} | {g(b)}")
    l = lambda d: f"gpud by >1% {d['main']['lat_gpu']['classes'].get('gpud', 0)}/{d['main']['lat_gpu']['both_feasible']}"
    print(f"  lat_gpu (periodic):  {l(a)} | {l(b)}")
    for m in ("pm15W", "pm15Wrs"):
        f = lambda d: f"same direction {d[m]['same_direction']}/{d[m]['both_feasible_in_both']}"
        print(f"  {m:8s}:           {f(a)} | {f(b)}")
    for h in ("H1", "H2"):
        f = lambda d: (f"{d['precision_swap'][h]['k']}/{d['precision_swap'][h]['n']} (ties {d['precision_swap'][h]['ties']}), "
                       f"Holm p {d['precision_swap'][h]['p_exp_holm']:.2g}")
        print(f"  {h} {a['precision_swap'][h]['cond']:6s}:         {f(a)} | {f(b)}")
    json.dump(res, open(f"{R}/sentdone_exploratory.json", "w"), indent=1, default=str)
