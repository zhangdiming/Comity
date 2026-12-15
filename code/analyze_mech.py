import collections, glob, json, os
import numpy as np

R = os.path.join(os.path.dirname(__file__), "results")
COMP = ("late", "gwait", "span", "ret", "launch")


def components(rec):
    x = {k: np.array([np.nan if v is None else v for v in rec[k]], float) for k in ("t_rel", "t_wake", "t_enq", "t_done", "g_s", "g_e")}
    ok = (np.array(rec["skip"]) == 0) & np.isfinite(x["t_done"])
    x = {k: v[ok] for k, v in x.items()}; gs, ge = x["g_s"] / 1e3, x["g_e"] / 1e3
    off = np.min(x["t_done"] - ge)
    return dict(total=(x["t_done"] - x["t_rel"]) * 1e3, late=(x["t_wake"] - x["t_rel"]) * 1e3,
                gwait=(off + gs - x["t_wake"]) * 1e3, span=(ge - gs) * 1e3, ret=(x["t_done"] - off - ge) * 1e3,
                launch=(x["t_enq"] - x["t_wake"]) * 1e3), int((~ok).sum())


def pooled(rows):
    cs = [components(r["rec"]) for r in rows]
    c = {k: np.concatenate([x[0][k] for x in cs]) for k in cs[0][0]}
    p98 = np.percentile(c["total"], 98); tail = c["total"] >= p98
    return dict(n=len(c["total"]), skipped=sum(x[1] for x in cs), p99=float(np.percentile(c["total"], 99)),
                p50=float(np.percentile(c["total"], 50)),
                p99_reps=[float(np.percentile(x[0]["total"], 99)) for x in cs],
                tail={k: float(c[k][tail].mean()) for k in COMP + ("total",)},
                median={k: float(np.median(c[k])) for k in COMP},
                own_miss=float(np.mean([r["miss"] for r in rows])) if rows[0].get("miss") is not None else None,
                cpu_own=float(np.mean([r["cpu_own"] for r in rows if r.get("cpu_own") is not None] or [np.nan])),
                gpu_load=float(np.mean([r["gpu_load"] for r in rows if r.get("gpu_load") is not None] or [np.nan])))


if __name__ == "__main__":
    rows = [json.loads(l) for f in sorted(glob.glob(f"{R}/mech_*.jsonl")) for l in open(f)]
    grp = collections.defaultdict(list)
    for r in rows: grp[(r["model"], r["cotenant"], r["cpu"], r["cfg"].split("-")[0])].append(r)
    S = {k: pooled(v) for k, v in grp.items()}
    out, lines = [], []
    w = lambda s: (print(s), lines.append(s))
    w("model              co-tenant cpu      | alone p99 | gpur p99  gpud p99  gap  | tail gap: late gwait span ret (launch) | own miss gpur/gpud | cpu_own gpur/gpud")
    for (m, ct, cpu) in sorted({k[:3] for k in S}):
        a, r_, d_ = (S.get((m, ct, cpu, p)) for p in ("alone", "gpur", "gpud"))
        if not (r_ and d_): continue
        gap = r_["p99"] - d_["p99"]; tg = {c: r_["tail"][c] - d_["tail"][c] for c in COMP}
        reps = [x - y for x, y in zip(r_["p99_reps"], d_["p99_reps"])]
        out.append(dict(model=m, cotenant=ct, cpu=cpu, alone_p99=a and a["p99"], gpur=r_, gpud=d_, gap=gap, gap_reps=reps,
                        tail_gap=tg, alone=a))
        w(f"{m:18s} {ct:9s} {cpu:8s} | {(a['p99'] if a else float('nan')):9.2f} | {r_['p99']:8.2f} {d_['p99']:8.2f} {gap:+6.2f} | "
          f"{tg['late']:+5.2f} {tg['gwait']:+5.2f} {tg['span']:+5.2f} {tg['ret']:+5.2f} ({tg['launch']:+5.2f}) | "
          f"{r_['own_miss'] * 100:5.2f}/{d_['own_miss'] * 100:5.2f} | {r_['cpu_own']:.2f}/{d_['cpu_own']:.2f}")
    w("\nisolation: gap shared -> isolated (share remaining), per co-tenant")
    for ct in ("lat_gpu", "lat_h2", "lat_h4"):
        n = n_half = n_pos = 0
        for m in sorted({o["model"] for o in out}):
            g = {o["cpu"]: o["gap"] for o in out if o["model"] == m and o["cotenant"] == ct}
            if "shared" in g and "isolated" in g:
                n += 1; n_pos += g["shared"] > 0
                if g["shared"] > 0 and g["isolated"] < g["shared"] / 2: n_half += 1
                w(f"  {ct:8s} {m:18s} {g['shared']:+6.2f} -> {g['isolated']:+6.2f}" +
                  (f"  ({g['isolated'] / g['shared']:.2f})" if g["shared"] > 0 else ""))
        if n: w(f"  {ct}: shared gap > 0 in {n_pos}/{n}; isolated gap < half the shared gap in {n_half}/{n_pos}")
    json.dump(out, open(f"{R}/mech_summary.json", "w"), indent=1)
    open(f"{R}/mech_analysis.txt", "w").write("\n".join(lines) + "\n")
