import collections, glob, gzip, json, os
import numpy as np
from analyze_r4 import phase_rows
from analyze_y3_tail import classes

C = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(C, "results")
TESTS = {"Y3": ("traces_yield3", "announced2-yield", "announced2"),
         "Y4": ("traces_lead", "announced2-yield-lead", "announced2-lead"),
         "Y5": ("traces_unseen", "announced2-yield-lead", "announced2-lead")}
LOAD = {1: 0.6, 3: 0.35, 5: 0.8, 6: 0.6, 8: 0.6}


def run(f):
    tr = json.load(gzip.open(f)); b = dict(tr["bounds"]); phs = sorted(int(k) for k in tr["ct_lat"])
    t_abs0 = tr["ct_rel"][0]["t0"] - b[phs[0]]
    ev = [(e[0] - t_abs0, *e[1:]) for e in tr["ctl_events"] if len(e) > 1]
    prow = {r["phase"]: r for r in phase_rows(f)[0] if r.get("ct_p99") is not None}
    recs = [r for r in tr["records"] if not r["dropped"] and "gate" in r["stages"] and "gpu" in r["stages"]]
    g0 = np.array([r["arrive"] + r["stages"]["gate"] for r in recs]); g1 = np.array([r["arrive"] + r["stages"]["gpu"] for r in recs])
    p1 = np.array([r["arrive"] + r["stages"]["end"] for r in recs]); ycfg = np.array([r["cfg"].endswith("-y") for r in recs])
    o = np.argsort(g0); g0, g1, p1, ycfg = g0[o], g1[o], p1[o], ycfg[o]
    out = []
    for ph, cr in zip(phs, tr["ct_rel"]):
        if LOAD.get(ph) == 0.8 or ph not in prow: continue
        lat = np.array([np.nan if x is None else x for x in tr["ct_lat"][str(ph)]["lat_ms"]], float); ok = np.isfinite(lat)
        if ok.sum() < 50: continue
        rel = np.array([b[ph] + x for x in cr["rel"]]); q = np.nanpercentile(lat, 99); med = np.nanmedian(lat)
        cls = classes(tr, b, ph, rel, lat, ev)

        og, op = np.zeros(len(rel), bool), np.zeros(len(rel), bool)
        for i, (t, l) in enumerate(zip(rel, lat)):
            if not np.isfinite(l): continue
            e = t + l / 1000; j = np.searchsorted(g0, e); lo = max(0, j - 60)
            s0, s1, s2 = g0[lo:j], g1[lo:j], p1[lo:j]
            og[i] = np.any(s1 > t); op[i] = (not og[i]) and np.any((s2 > t) & (s1 < e))

        t_end = b.get(ph + 1, tr["duration"]); P = float(np.median(np.diff(rel)))
        sel = (g1 >= rel[0]) & (g1 < rel[-1]) & ycfg
        lock = None
        if sel.sum() > 20:
            k = np.searchsorted(rel, g1[sel], side="right") - 1; x = np.clip((g1[sel] - rel[k]) / P, 0, 0.999)
            lock = dict(R=float(abs(np.mean(np.exp(2j * np.pi * x)))), early=float(np.mean(x < 0.25)), n=int(sel.sum()))
        gspan = (g1 - g0)[(g0 >= b[ph]) & (g0 < t_end) & ycfg]
        nfb = sum(1 for e in ev if e[1] == "fallback" and b[ph] <= e[0] < t_end)
        fbj = np.isin(cls, ("hold", "backlog")) & ok; a = prow[ph]["ct_p99"] / q
        out.append(dict(seed=int(os.path.basename(f)[:-8].rsplit("_s", 1)[1]), phase=ph, ct_p99=prow[ph]["ct_p99"], n=int(ok.sum()),
                        n_fb=nfb, fb_share=float(fbj.sum() / ok.sum()),
                        p99_nofb=float(np.nanpercentile(lat[ok & ~fbj], 99) * a) if (ok & ~fbj).sum() >= 50 else None,
                        state=collections.Counter(cls[ok]), top=collections.Counter(cls[ok & (lat >= q)]),
                        ov=dict(gpu=float(og[ok].mean()), post=float(op[ok].mean()),
                                lat_gpu=float(np.nanmedian(lat[og & ok]) / med) if (og & ok).any() else None,
                                lat_post=float(np.nanmedian(lat[op & ok]) / med) if (op & ok).any() else None,
                                lat_none=float(np.nanmedian(lat[~og & ~op & ok]) / med) if (~og & ~op & ok).any() else None,
                                top_gpu=float(og[ok & (lat >= q)].mean()), top_post=float(op[ok & (lat >= q)].mean())),
                        lock=lock, gpu_ms=float(np.median(gspan) * 1e3) if len(gspan) else None))
    return out


def agg(rows):
    st, top = collections.Counter(), collections.Counter()
    for r in rows: st.update(r["state"]); top.update(r["top"])
    ns, nt = sum(st.values()) or 1, sum(top.values()) or 1
    m = lambda k, s: float(np.nanmean([r[s][k] if r[s] and r[s].get(k) is not None else np.nan for r in rows]))
    return dict(n_phases=len(rows), ct_p99=float(np.mean([r["ct_p99"] for r in rows])),
                fb_per_phase=float(np.mean([r["n_fb"] for r in rows])), fb_share=float(np.mean([r["fb_share"] for r in rows])),
                p99_nofb=float(np.mean([r["p99_nofb"] if r["p99_nofb"] is not None else r["ct_p99"] for r in rows])),
                state={k: round(v / ns, 3) for k, v in st.most_common()}, top={k: round(v / nt, 3) for k, v in top.most_common()},
                overlap={k: m(k, "ov") for k in ("gpu", "post", "lat_gpu", "lat_post", "lat_none", "top_gpu", "top_post")},
                lock_R=m("R", "lock"), lock_early=m("early", "lock"),
                gpu_ms=float(np.nanmedian([r["gpu_ms"] for r in rows if r["gpu_ms"] is not None] or [np.nan])))


if __name__ == "__main__":
    S = {}
    for t, (d, Y, N) in TESTS.items():
        for f in sorted(glob.glob(os.path.join(C, d, "*.json.gz"))):
            base = os.path.basename(f)[:-8]; m, rest = base.split("_announced", 1); rt = "announced" + rest.rsplit("_s", 1)[0]
            if rt not in (Y, N): continue
            S.setdefault(t, {}).setdefault(m, {}).setdefault("yield" if rt == Y else "noyield", []).extend(run(f))
        print("done", t, flush=True)
    out = {t: {m: {a: agg(v) for a, v in arms.items()} for m, arms in ms.items()} for t, ms in S.items()}

    from scipy.stats import wilcoxon
    for t, ms in S.items():
        for m, arms in ms.items():
            Yd = {(r["seed"], r["phase"]): r for r in arms.get("yield", [])}; Nd = {(r["seed"], r["phase"]): r for r in arms.get("noyield", [])}
            ks = sorted(set(Yd) & set(Nd)); clean = [k for k in ks if Yd[k]["n_fb"] == 0 and Nd[k]["n_fb"] == 0]
            def con(keys, f="ct_p99"):
                d = [Yd[k][f] - Nd[k][f] for k in keys if Yd[k][f] is not None and Nd[k][f] is not None]
                return dict(n=len(d), mean_diff=float(np.mean(d)) if d else None, lower=int(sum(x < 0 for x in d)),
                            p=float(wilcoxon(d).pvalue) if len(d) >= 6 and any(d) else None)
            out[t][m]["paired"] = dict(all=con(ks), no_fallback=con(clean), nofb_jobs=con(ks, "p99_nofb"),
                                       fb_phases_yield=int(sum(Yd[k]["n_fb"] > 0 for k in ks)), fb_phases_noyield=int(sum(Nd[k]["n_fb"] > 0 for k in ks)))
    json.dump(out, open(os.path.join(R, "seg_diag_exploratory.json"), "w"), indent=1)
    for t, ms in out.items():
        for m, arms in sorted(ms.items()):
            print(t, m, "paired", json.dumps(arms["paired"]))
            for a, x in arms.items():
                if a == "paired": continue
                print(t, f"{m:18s} {a:8s} fb/phase {x['fb_per_phase']:.2f} fb_share {x['fb_share']:.3f} p99 {x['ct_p99']:.2f} p99_nofb {x['p99_nofb']:.2f}")
                print(t, f"{m:18s} {a:8s} p99 {x['ct_p99']:.2f} gpu_ms {x['gpu_ms']:.1f} ov {x['overlap']['gpu']:.2f}/{x['overlap']['post']:.2f}"
                      f" lat g/p/n {x['overlap']['lat_gpu']:.2f}/{x['overlap']['lat_post']:.2f}/{x['overlap']['lat_none']:.2f}"
                      f" top g/p {x['overlap']['top_gpu']:.2f}/{x['overlap']['top_post']:.2f} lock {x['lock_R']:.2f}/{x['lock_early']:.2f}"
                      f" top {dict(list(x['top'].items())[:4])}")
