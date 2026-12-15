import glob, gzip, json, os, sys
import numpy as np
from scipy.stats import spearmanr
from analyze_r4 import phase_rows
from analyze_heldout import paired
from analyze_yield3 import timing, platform, paired_runs, holm, name, PERIODIC, BEST_EFFORT, TASK, HELDOUT
from analyze_lead import unprotected

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
NEW, NOY = "announced2-yield-lead", "announced2-lead"
RTS = (NEW, NOY)
UNSEEN = ("lat_fast", "lat_vit", "lat_slow", "lat_jit", "lat_pair")
PLAIN, DEPART = ("lat_fast", "lat_vit", "lat_slow"), ("lat_jit", "lat_pair")
LOAD = {1: 0.6, 3: 0.35, 5: 0.8, 6: 0.6, 8: 0.6}


def release_times(tr):

    b = dict(tr["bounds"]); phs = sorted(int(k) for k in tr["ct_lat"]); out = {}
    if not phs: return out
    t_abs0 = tr["ct_rel"][0]["t0"] - b[phs[0]]
    for ph, cr in zip(phs, tr["ct_rel"]):
        lat = np.array([np.nan if x is None else x for x in tr["ct_lat"][str(ph)]["lat_ms"]])
        rel = np.array(cr["rel"])
        assert len(rel) == len(lat), (ph, len(rel), len(lat))
        out[ph] = dict(t=cr["t0"] + rel, lat=lat, start=cr["t0"], end=t_abs0 + b.get(ph + 1, tr["duration"]))
    return out


def phase_hints(tr, ph, rt_):

    return [h for h in tr["announced"] if rt_["start"] <= h[1] < rt_["end"]]


def split_rows(files, skip=5.0):

    arr, st = [], []
    for f in files:
        tr = json.load(gzip.open(f)); m, rt, seed = name(f, tr)
        for ph, x in release_times(tr).items():
            P = tr["phases"][ph]; a = tr["alone"][P["lat"]]["ct_p99"]
            if not len(x["t"]): continue
            d = x["t"] - x["t"][0]
            for out, sel in ((arr, d < skip), (st, d >= skip)):
                y = x["lat"][sel]
                if np.isfinite(y).any():
                    out.append(dict(model=m, rt=rt, seed=seed, phase=ph, cond=P["lat"], ct_p99=float(np.nanpercentile(y, 99)) / a))
    return arr, st


def jitter_and_offset(files):

    jit, pair = [], []
    for f in files:
        tr = json.load(gzip.open(f)); m, rt, seed = name(f, tr)
        for ph, x in release_times(tr).items():
            P = tr["phases"][ph]; hs = phase_hints(tr, ph, x)
            if P["lat"] in ("lat_jit", "lat_d_jit") and len(hs) == 1 and len(x["t"]):
                _, t0, per, _ = hs[0]; dl = ((x["t"] - t0) % per) * 1e3; med = np.nanmedian(x["lat"])
                jit.append(dict(model=m, rt=rt, seed=seed, phase=ph, delay_ms=dl.tolist(), lat_rel=(x["lat"] / med).tolist()))
            if P["lat"] in ("lat_pair", "lat_d_pair") and len(hs) == 2:
                per = hs[0][2]; off = ((hs[1][1] - hs[0][1]) % per) / per
                y = x["lat"]; a = tr["alone"][P["lat"]]["ct_p99"]
                pair.append(dict(model=m, rt=rt, seed=seed, phase=ph, offset=float(min(off, 1 - off)),
                                 intended=float(P["gpulat"].split(":")[3]),
                                 ct_p99=float(np.nanpercentile(y, 99)) / a if np.isfinite(y).any() else None))
    return jit, pair


def smoke(files):

    jit, pair = jitter_and_offset(files)
    for f in files:
        tr = json.load(gzip.open(f)); m, rt, seed = name(f, tr)
        for ph, x in release_times(tr).items():
            P = tr["phases"][ph]; hz = float(P["gpulat"].split(":")[1]); n_exp = 2 if ":x2" in P["gpulat"] else 1
            print(os.path.basename(f), ph, P["lat"], "announcements", len(phase_hints(tr, ph, x)), "of", n_exp,
                  "releases", len(x["t"]), "expected about", round(n_exp * hz * (x["end"] - x["start"])))
    for j in jit:
        print("jitter", j["rt"], j["phase"], "delay ms min %.3f max %.3f" % (min(j["delay_ms"]), max(j["delay_ms"])), "n", len(j["delay_ms"]))
    for p in pair:
        print("pair", p["rt"], p["phase"], "offset %.4f" % p["offset"], "intended", p["intended"])
    al = [json.loads(l) for l in open(f"{R}/alone_unseen_smoke.jsonl")]
    for r in al: print("alone", r["cond"], "releases", r["ct_n"], "announcements", len(r["announced"]))


if __name__ == "__main__":
    sm = "--smoke" in sys.argv; argv = [x for x in sys.argv[1:] if x != "--smoke"]
    tdir = argv[0] if argv else os.path.join(os.path.dirname(os.path.abspath(__file__)), "traces_unseen_smoke" if sm else "traces_unseen")
    files = sorted(glob.glob(f"{tdir}/*.json.gz"))
    if sm: smoke(files); sys.exit(0)
    rows, runs, cov = [], [], []
    for f in files:
        rows += phase_rows(f)[0]
        tr = json.load(gzip.open(f)); m, rt, seed = name(f, tr); ev = [e for e in tr["ctl_events"] if len(e) > 1]
        runs.append(dict(model=m, rt=rt, seed=seed, fallbacks=sum(1 for e in ev if e[1] == "fallback"), **platform(tr)))
        un = unprotected(tr)
        for ph, d in timing(tr).items():
            cov.append(dict(model=m, rt=rt, seed=seed, phase=ph, cond=tr["phases"][ph].get("lat"), unprotected=un.get(ph),
                            **{k: v for k, v in d.items() if k != "events"}))
    arrival, steady = split_rows(files); jit, pair = jitter_and_offset(files)
    S = dict(n_traces=len(files))
    lvl = lambda rs, rt, sel=lambda r: True: float(np.mean([r["ct_p99"] for r in rs if r["rt"] == rt and r["phase"] in PERIODIC
                                                           and r.get("ct_p99") is not None and sel(r)] or [np.nan]))
    cv = lambda rt, q, sel=lambda c: True: float(np.mean([c[q] for c in cov if c["rt"] == rt and c["phase"] in PERIODIC
                                                         and c[q] is not None and sel(c)] or [np.nan]))
    of = lambda ct: (lambda r: r["cond"] == ct)
    grp = lambda cts: (lambda r: r["cond"] in cts)

    def level_set(rt, sel=lambda r: True):
        return dict(ct_p99=lvl(rows, rt, sel), ct_p99_arrival=lvl(arrival, rt, sel), ct_p99_steady=lvl(steady, rt, sel),
                    coverage=cv(rt, "coverage", sel), unprotected=cv(rt, "unprotected", sel),
                    delay_median=float(np.median([c["delay"] for c in cov if c["rt"] == rt and c["phase"] in PERIODIC and sel(c)
                                                  and c["delay"] is not None] or [np.nan])),
                    never_yielded=sum(1 for c in cov if c["rt"] == rt and c["phase"] in PERIODIC and sel(c) and c["delay"] is None),
                    fallbacks=int(sum(c["fallbacks"] for c in cov if c["rt"] == rt and c["phase"] in PERIODIC and sel(c))),
                    ct_miss=float(np.mean([r["ct_miss"] for r in rows if r["rt"] == rt and r["phase"] in PERIODIC and sel(r)
                                           and r.get("ct_miss") is not None] or [np.nan])))
    S["levels"] = {rt: dict(**level_set(rt), fallbacks_per_run=float(np.mean([r["fallbacks"] for r in runs if r["rt"] == rt])),
                            miss=float(np.mean([r["miss"] for r in runs if r["rt"] == rt])),
                            miss_max=float(max(r["miss"] for r in runs if r["rt"] == rt))) for rt in RTS}
    S["per_cotenant_levels"] = {ct: {rt: level_set(rt, of(ct)) for rt in RTS} for ct in UNSEEN}
    S["per_cotenant_load"] = {ct: {str(L): {rt: lvl(rows, rt, lambda r, ct=ct, L=L: r["cond"] == ct and LOAD[r["phase"]] == L) for rt in RTS}
                                   for L in (0.35, 0.6, 0.8)} for ct in UNSEEN}
    S["per_phase"] = {ph: {rt: level_set(rt, lambda r, ph=ph: r["phase"] == ph) for rt in RTS} for ph in PERIODIC}
    S["per_model"] = {m: {rt: dict(ct_p99=lvl(rows, rt, lambda r, m=m: r["model"] == m),
                                   miss=float(np.mean([r["miss"] for r in runs if r["rt"] == rt and r["model"] == m] or [np.nan])),
                                   fallbacks=float(np.mean([r["fallbacks"] for r in runs if r["rt"] == rt and r["model"] == m] or [np.nan])))
                          for rt in RTS} for m in sorted({r["model"] for r in runs})}
    S["per_task_levels"] = {t: {rt: lvl(rows, rt, lambda r, t=t: TASK[r["model"]] == t) for rt in RTS} for t in ("det", "seg", "cls")}
    h1 = paired(rows, NEW, NOY, "ct_p99", PERIODIC, grp(PLAIN)); h2 = paired(rows, NEW, NOY, "ct_p99", PERIODIC, grp(DEPART))
    h1["p_holm"], h2["p_holm"] = holm([h1["p"], h2["p"]])
    S["primary"] = dict(H1_plain=h1, H2_depart=h2)
    pc = {ct: paired(rows, NEW, NOY, "ct_p99", PERIODIC, of(ct)) for ct in UNSEEN}
    for ct, adj in zip(UNSEEN, holm([pc[ct]["p"] for ct in UNSEEN])): pc[ct]["p_holm"] = adj
    S["secondary"] = {
        "all_five": paired(rows, NEW, NOY, "ct_p99", PERIODIC),
        "per_cotenant": pc,
        **{f"{lab}_{g}": paired(rs, NEW, NOY, "ct_p99", PERIODIC, sel)
           for lab, rs in (("arrival", arrival), ("steady", steady))
           for g, sel in (("all", lambda r: True), ("plain", grp(PLAIN)), ("depart", grp(DEPART)))},
        "heldout_models": paired(rows, NEW, NOY, "ct_p99", PERIODIC, lambda r: r["model"] in HELDOUT),
        "dev_models": paired(rows, NEW, NOY, "ct_p99", PERIODIC, lambda r: r["model"] not in HELDOUT),
        "miss_all": paired(rows, NEW, NOY, "miss", None), "miss_periodic": paired(rows, NEW, NOY, "miss", PERIODIC),
        "fallbacks_per_run": paired_runs(runs, NEW, NOY, "fallbacks"), "run_miss": paired_runs(runs, NEW, NOY, "miss")}
    S["criterion_met"] = S["levels"][NEW]["miss"] - S["levels"][NOY]["miss"] <= 0.01
    S["reported"] = {
        "per_cotenant_arrival_steady": {ct: {lab: paired(rs, NEW, NOY, "ct_p99", PERIODIC, of(ct)) for lab, rs in (("arrival", arrival), ("steady", steady))}
                                        for ct in UNSEEN},
        "per_task": {t: paired(rows, NEW, NOY, "ct_p99", PERIODIC, lambda r, t=t: TASK[r["model"]] == t) for t in ("det", "seg", "cls")},
        "coverage": paired(cov, NEW, NOY, "coverage", PERIODIC),
        "best_effort_thr": {rt: float(np.mean([r["ct_thr"] for r in rows if r["rt"] == rt and r["phase"] in BEST_EFFORT
                                               and r.get("ct_thr") is not None] or [np.nan])) for rt in RTS}}

    S["jitter"] = {}
    for rt in RTS:
        d = np.concatenate([j["delay_ms"] for j in jit if j["rt"] == rt] or [np.zeros(0)])
        l = np.concatenate([j["lat_rel"] for j in jit if j["rt"] == rt] or [np.zeros(0)]); ok = np.isfinite(l)
        S["jitter"][rt] = dict(n=int(ok.sum()), delay_min=float(d.min()) if len(d) else None, delay_max=float(d.max()) if len(d) else None,
                               spearman=float(spearmanr(d[ok], l[ok])[0]) if ok.sum() > 2 else None,
                               by_third={f"{lo:.2f}-{hi:.2f}": float(np.mean(l[ok & (d >= lo) & (d < hi)])) if (ok & (d >= lo) & (d < hi)).any() else None
                                         for lo, hi in ((0, 2 / 3), (2 / 3, 4 / 3), (4 / 3, 2.0001))})
    S["pair"] = {rt: dict(n=sum(1 for p in pair if p["rt"] == rt),
                          offsets=[round(p["offset"], 3) for p in pair if p["rt"] == rt],
                          spearman_offset_p99=float(spearmanr([p["offset"] for p in pair if p["rt"] == rt and p["ct_p99"] is not None],
                                                              [p["ct_p99"] for p in pair if p["rt"] == rt and p["ct_p99"] is not None])[0])
                          if sum(1 for p in pair if p["rt"] == rt) > 2 else None) for rt in RTS}
    st = [json.loads(l) for l in open(f"{R}/unseen_tl_stats.jsonl")]
    S["modes"] = {rt: {q: float(np.mean([s["gate"][q] / s["gate"]["submitted"] for s in st if s["rt"] == rt]))
                       for q in ("predict", "react", "off", "gated", "forced")} for rt in RTS}
    S["platform"] = {rt: {k: (float(max(r[k] for r in runs if r["rt"] == rt)) if k in ("power_max", "tj_max", "mem_used_max", "rss_max", "throttle", "clk_cap")
                              else float(min(r[k] for r in runs if r["rt"] == rt)) if k == "gpu_mhz_min"
                              else float(np.mean([r[k] for r in runs if r["rt"] == rt and r[k] is not None])))
                          for k in ("power", "power_max", "tj_max", "throttle", "clk_cap", "gpu_mhz_min", "mem_used_max", "rss_max", "cooldown_s")}
                     for rt in RTS}
    S["power_per_model"] = {m: {rt: float(np.mean([s["power"] for s in st if s["model"] == m and s["rt"] == rt] or [np.nan])) for rt in RTS}
                            for m in sorted({s["model"] for s in st})}
    S["alone"] = {}
    for f in sorted(glob.glob(f"{R}/alone_unseen_*.jsonl")):
        if f.endswith("_smoke.jsonl"): continue
        for l in open(f):
            r = json.loads(l); S["alone"].setdefault(r["cond"], []).append(dict(model=r["model"], ct_p99=r["ct_p99"], gpu_load=r["gpu_load"]))
    json.dump(S, open(f"{R}/unseen_summary.json", "w"), indent=1, default=float)
    for k in S: print(k, json.dumps(S[k], default=float))
