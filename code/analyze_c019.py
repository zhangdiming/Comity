import argparse, collections, glob, json, math, os

MODELS = ["mobilenetv3_small", "efficientnet_lite0", "deit_tiny", "yolov8n", "yolo11n", "yolo11n_seg"]
BE = ("be32", "be16", "gpu1"); TIE = 0.01


def load(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def cells(rows, cond, metric):

    alone = {r["model"]: r for r in rows if r["cfg"] == "alone" and r["cond"] == cond}
    by = collections.defaultdict(list)
    for r in rows:
        if r["cfg"] != "alone" and r["cond"] == cond: by[(r["model"], r["load"])].append(r)
    out = {}
    for key, rs in sorted(by.items()):
        best = min(r["miss"] for r in rs); ok = [r for r in rs if r["miss"] <= best + 0.005 and r["miss"] <= 0.02]
        v = {}
        for p in ("gpur", "gpud"):
            q = [r for r in ok if r["cfg"].startswith(p + "-")]
            if metric == "thr":
                xs = [r["ct_gpu_rate"] / alone[key[0]]["ct_gpu_rate"] for r in q if r.get("ct_gpu_rate")]
                v[p] = max(xs) if xs else None
            else:
                xs = [r[metric] for r in q if r.get(metric) is not None]; v[p] = min(xs) if xs else None
        if v["gpur"] is None or v["gpud"] is None:
            out[key] = "gpur only" if v["gpur"] is not None else "gpud only" if v["gpud"] is not None else "neither"
        else:
            gap = v["gpud"] / v["gpur"] - 1 if metric == "thr" else v["gpur"] / v["gpud"] - 1
            out[key] = (gap, v["gpur"], v["gpud"])
    return out


def count(cs):
    n = collections.Counter()
    for v in cs.values():
        if isinstance(v, str): n[v] += 1
        else: n["gpud" if v[0] > TIE else "gpur" if v[0] < -TIE else "tie"] += 1
    return n


def sign_p(k, n):

    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n if n else 1.0


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0.0] * len(ps); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i])); adj[i] = run
    return adj


def verdict(n, expected, p_exp, p_opp, alpha=0.05):
    if p_exp < alpha and n[expected] > n["gpud" if expected == "gpur" else "gpur"]: return "same direction as the original"
    if p_opp < alpha: return "reversed"
    return "undetermined"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", default="results/charac7_*.jsonl"); ap.add_argument("--json", default=None)
    a = ap.parse_args()
    rows = sum((load(p) for p in sorted(glob.glob(a.files))), [])
    reg = sum((load(f"results/{f}_{m}.jsonl") for m in MODELS for f in ("charac2", "charac3")), [])
    res = {}

    print("== cells per condition (both feasible: gpud / gpur / tie at +-1%; one placement feasible; neither)")
    table = {}
    for name, rs, cond, metric in [("gpu1 (registered)", reg, "gpu1", "thr"), ("be32", rows, "be32", "thr"),
                                   ("be16", rows, "be16", "thr"), ("lat_gpu (registered)", reg, "lat_gpu", "ct_p99"),
                                   ("per16", rows, "per16", "ct_p99"), ("per32", rows, "per32", "ct_p99")]:
        cs = cells(rs, cond, metric); n = count(cs); table[name] = cs
        print(f"{name:22s} gpud {n['gpud']:2d}  gpur {n['gpur']:2d}  tie {n['tie']:2d} | gpur only {n['gpur only']:2d}"
              f"  gpud only {n['gpud only']:2d}  neither {n['neither']:2d}")
        res[name] = dict(n)

    print("\n== primary")
    prim = {}
    for h, name, expected in (("H1", "be16", "gpur"), ("H2", "per32", "gpud")):
        n = count(table[name]); nt = n["gpud"] + n["gpur"]; opp = "gpud" if expected == "gpur" else "gpur"
        prim[h] = dict(cond=name, expected=expected, k=n[expected], k_opp=n[opp], n=nt,
                       p_exp=sign_p(n[expected], nt), p_opp=sign_p(n[opp], nt))
    adj = holm([prim[h]["p_exp"] for h in prim] + [prim[h]["p_opp"] for h in prim])
    for i, h in enumerate(prim):
        prim[h]["p_exp_holm"] = adj[i]; prim[h]["p_opp_holm"] = adj[i + len(prim)]
        n = count(table[prim[h]["cond"]])
        prim[h]["verdict"] = verdict(n, prim[h]["expected"], prim[h]["p_exp_holm"], prim[h]["p_opp_holm"])
        print(f"{h} {prim[h]['cond']}: {prim[h]['expected']} more considerate in {prim[h]['k']} of {prim[h]['n']} non-tied "
              f"cells, the other placement in {prim[h]['k_opp']}; p (Holm) {prim[h]['p_exp_holm']:.4g}, "
              f"opposite {prim[h]['p_opp_holm']:.4g} -> {prim[h]['verdict']}")
    res["primary"] = prim

    print("\n== secondary: cell-by-cell agreement with the in-session control (cells where both conditions have a gap)")
    agree = {}
    for new, ctl in (("be16", "be32"), ("per32", "per16")):
        k = n = 0; lines = []
        for key, v in table[new].items():
            w = table[ctl].get(key)
            if isinstance(v, str) or not isinstance(w, tuple): continue
            sv = (v[0] > TIE) - (v[0] < -TIE); sw = (w[0] > TIE) - (w[0] < -TIE); n += 1; k += sv == sw
            lines.append(f"   {key[0]:18s} {key[1]:.2f}  {ctl} {w[0]:+.3f}  {new} {v[0]:+.3f}")
        agree[new] = dict(same_class=k, cells=n); print(f"{new} vs {ctl}: same class (gpud/gpur/tie) in {k} of {n}")
        print("\n".join(lines))
    res["agreement"] = agree

    print("\n== secondary: other metrics")
    for name, cond, metric in (("be32 job p99", "be32", "bejob_p99"), ("be16 job p99", "be16", "bejob_p99"),
                               ("be32 job mean", "be32", "bejob_mean"), ("be16 job mean", "be16", "bejob_mean"),
                               ("per16 mean", "per16", "ct_mean"), ("per32 mean", "per32", "ct_mean")):
        n = count(cells(rows, cond, metric)); res[name] = dict(n)
        print(f"{name:14s} gpud {n['gpud']:2d}  gpur {n['gpur']:2d}  tie {n['tie']:2d} | one placement "
              f"{n['gpur only'] + n['gpud only']:2d}  neither {n['neither']:2d}")

    print("\n== co-tenants alone (this session)")
    for r in rows:
        if r["cfg"] == "alone":
            print(f"   {r['model']:18s} {r['cond']:6s} pos {r.get('position')} gov {r.get('governor')} "
                  f"ct_gpu {r.get('ct_gpu_rate') and round(r['ct_gpu_rate'], 1)} job p50 {r.get('bejob_p50') and round(r['bejob_p50'], 2)} "
                  f"p50 {r.get('ct_p50') and round(r['ct_p50'], 2)} p99 {r.get('ct_p99') and round(r['ct_p99'], 2)} "
                  f"gpu_load {r.get('gpu_load') and round(r['gpu_load'], 2)} temp {r.get('temp_c')}")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1, default=str)
