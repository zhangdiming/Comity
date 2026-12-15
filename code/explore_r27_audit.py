import glob, gzip, json, math, os, re
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
R = next(d for d in (os.path.join(HERE, "results"), os.path.join(HERE, "..", "code", "results")) if os.path.isdir(d))
T27 = next((d for d in (os.path.join(HERE, "traces_r27"), os.path.join(HERE, "..", "code", "traces_r27")) if os.path.isdir(d)), None)
T7 = next((d for d in (os.path.join(HERE, "traces_y7"), os.path.join(HERE, "..", "code", "traces_y7")) if os.path.isdir(d)), None)

ADMITTED7 = ("mobilenetv3_small", "efficientnet_lite0", "deit_tiny", "yolov8n", "yolo11n", "yolov8s", "yolo11s")
SEG2 = ("yolo11n_seg", "yolov8n_seg")
ALL9 = ADMITTED7 + SEG2


def exact_wilcoxon_less(diffs):

    nz = [float(d) for d in diffs if d != 0.0]
    n = len(nz)
    if n == 0:
        return 1.0
    pairs = sorted((abs(d), i, d > 0.0) for i, d in enumerate(nz))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_r = 0.5 * (i + 1 + j + 1)
        for k in range(i, j + 1):
            ranks[k] = avg_r
        i = j + 1
    w_pos = sum(ranks[k] for k in range(n) if pairs[k][2])

    w2_obs = int(round(2 * w_pos))
    dp = defaultdict(int)
    dp[0] = 1
    for r in ranks:
        r2 = int(round(2 * r))
        ndp = dict(dp)
        for s, cnt in dp.items():
            ndp[s + r2] = ndp.get(s + r2, 0) + cnt
        dp = ndp
    le = sum(cnt for s, cnt in dp.items() if s <= w2_obs)
    return le / float(1 << n)


out = {}


prev_path = os.path.join(R, "r27_audit_exploratory.json")
if T27 is not None:
    audit = {"models": {}, "total_runs": 0, "total_completed": 0, "total_yielding": 0,
             "total_waited_gt_0p1ms": 0, "total_yielding_compared": 0,
             "mismatches_yielding_vs_nonyielding": 0, "mismatches_within_any_placement_img": 0}
    phase_miss = defaultdict(lambda: {"le06_sent": 0, "le06_miss": 0, "l08_sent": 0, "l08_miss": 0})
    tl_mem_max_gb = 0.0
    tl_throttles = 0
    tl_clk_caps = 0
    tl_gpu_mhz_min, tl_gpu_mhz_max = 1e9, 0.0

    for m in ALL9:
        pat = re.compile(rf"^{re.escape(m)}_(fixed-no-yield|noloop|comity-full|comity-Gp90|naive-stack)_s\d+\.json\.gz$")
        paths = sorted(p for p in glob.glob(os.path.join(T27, f"{m}_*_s*.json.gz")) if pat.match(os.path.basename(p)))
        ref_ny, seen_all = {}, {}
        if T7 is not None:
            for p7 in sorted(glob.glob(os.path.join(T7, f"{m}_announced2-*_s*.json.gz"))):
                if not os.path.basename(p7).startswith(m + "_announced2-"):
                    continue
                with gzip.open(p7) as fh:
                    tr7 = json.load(fh)
                for r7 in tr7["records"]:
                    if not r7.get("dropped") and r7.get("result") and not r7["cfg"].endswith("-y"):
                        k7 = (r7["cfg"].split("-")[0], r7["img"])
                        if k7 not in ref_ny:
                            ref_ny[k7] = r7["result"]
        n_comp = n_y = n_wait = n_y_cmp = mis_y = mis_all = 0

        loaded = []
        for p in paths:
            with gzip.open(p) as fh:
                tr = json.load(fh)
            loaded.append(tr)
            audit["total_runs"] += 1
            rt = tr["runtime"]
            slo = tr["slo"]
            for t in tr.get("telemetry", []):
                if t.get("mem_used_mb"):
                    tl_mem_max_gb = max(tl_mem_max_gb, t["mem_used_mb"] / 1024.0)
                if t.get("throttle"):
                    tl_throttles += 1
                if t.get("clk_cap"):
                    tl_clk_caps += 1
                if t.get("gpu_mhz"):
                    tl_gpu_mhz_min = min(tl_gpu_mhz_min, t["gpu_mhz"])
                    tl_gpu_mhz_max = max(tl_gpu_mhz_max, t["gpu_mhz"])
            for r in tr["records"]:
                ph = r.get("phase", -1)
                missed = bool(r.get("dropped") or (r.get("lat") is not None and r["lat"] > slo))
                if ph == 5:
                    phase_miss[(m, rt)]["l08_sent"] += 1
                    phase_miss[(m, rt)]["l08_miss"] += int(missed)
                elif 0 <= ph <= 6:
                    phase_miss[(m, rt)]["le06_sent"] += 1
                    phase_miss[(m, rt)]["le06_miss"] += int(missed)
                if r.get("dropped") or not r.get("result"):
                    continue
                n_comp += 1
                cfg = r["cfg"]
                key = (cfg.split("-")[0], r["img"])
                res = r["result"]
                if key not in seen_all:
                    seen_all[key] = res
                elif seen_all[key] != res:
                    mis_all += 1
                if cfg.endswith("-y"):
                    n_y += 1
                    st = r.get("stages", {})
                    if (st.get("gate", 0.0) - st.get("gate0", 0.0)) > 1e-4:
                        n_wait += 1
                else:
                    if key not in ref_ny:
                        ref_ny[key] = res
        for tr in loaded:
            for r in tr["records"]:
                if r.get("dropped") or not r.get("result") or not r["cfg"].endswith("-y"):
                    continue
                key = (r["cfg"].split("-")[0], r["img"])
                if key in ref_ny:
                    n_y_cmp += 1
                    if r["result"] != ref_ny[key]:
                        mis_y += 1
        audit["models"][m] = {
            "runs": len(paths), "completed": n_comp, "yielding": n_y, "waited_gt_0p1ms": n_wait,
            "yielding_compared": n_y_cmp, "mismatches_yielding_vs_nonyielding": mis_y,
            "mismatches_within_any_placement_img": mis_all,
        }
        audit["total_completed"] += n_comp
        audit["total_yielding"] += n_y
        audit["total_waited_gt_0p1ms"] += n_wait
        audit["total_yielding_compared"] += n_y_cmp
        audit["mismatches_yielding_vs_nonyielding"] += mis_y
        audit["mismatches_within_any_placement_img"] += mis_all

    pm_summary = {}
    for (m, rt), d in sorted(phase_miss.items()):
        pm_summary[f"{m}:{rt}"] = {
            "miss_le06_pct": round(100.0 * d["le06_miss"] / max(1, d["le06_sent"]), 3),
            "miss_l08_pct": round(100.0 * d["l08_miss"] / max(1, d["l08_sent"]), 3),
        }
    out["yield_output_audit_r27"] = audit
    out["trace_telemetry_r27_tl"] = {
        "mem_max_gb": round(tl_mem_max_gb, 2),
        "throttle_samples": tl_throttles,
        "clk_cap_samples": tl_clk_caps,
        "gpu_mhz_sample_min": round(tl_gpu_mhz_min, 1),
        "gpu_mhz_sample_max": round(tl_gpu_mhz_max, 1),
    }
    out["phase_load_misses"] = pm_summary
elif os.path.exists(prev_path):
    prev = json.load(open(prev_path))
    for k in ("yield_output_audit_r27", "trace_telemetry_r27_tl", "phase_load_misses"):
        out[k] = prev.get(k)


tl_rows = [json.loads(line) for line in open(os.path.join(R, "r27_tl_stats.jsonl"))]
by_ms_rt = {(r["model"], r["seed"], r["rt"]): r for r in tl_rows}
seeds = sorted({r["seed"] for r in tl_rows})

other6 = [m for m in ADMITTED7 if m != "mobilenetv3_small"]
diffs_other6 = [100.0 * (by_ms_rt[(m, s, "comity-full")]["miss"] - by_ms_rt[(m, s, "fixed-no-yield")]["miss"])
                for m in other6 for s in seeds]
diffs_mnv3 = [100.0 * (by_ms_rt[("mobilenetv3_small", s, "comity-full")]["miss"]
                       - by_ms_rt[("mobilenetv3_small", s, "fixed-no-yield")]["miss"]) for s in seeds]

be_admitted7 = {}
for rt in ("fixed-no-yield", "noloop", "comity-full"):
    rs = [by_ms_rt[(m, s, rt)] for m in ADMITTED7 for s in seeds]
    be_admitted7[rt] = {
        "be_gpu_thr": round(sum(r["be_gpu_thr"] for r in rs) / len(rs), 4),
        "be_cpu_thr": round(sum(r["be_cpu_thr"] for r in rs) / len(rs), 4),
    }


model_rt_pw = defaultdict(list)
for r in tl_rows:
    model_rt_pw[(r["model"], r["rt"])].append(r["power_w"])
model_means = {k: sum(v) / len(v) for k, v in model_rt_pw.items()}
max_delta_tl = max(
    max(v for (m2, _), v in model_means.items() if m2 == m) - min(v for (m2, _), v in model_means.items() if m2 == m)
    for m in ALL9
)
tl_peaks = [r["temp_max_c"] for r in tl_rows]

out["timeline_exploratory"] = {
    "other6_admitted": {
        "n_runs": len(diffs_other6),
        "no_yield_miss_pct": round(100.0 * sum(by_ms_rt[(m, s, "fixed-no-yield")]["miss"] for m in other6 for s in seeds) / len(diffs_other6), 3),
        "comity_full_miss_pct": round(100.0 * sum(by_ms_rt[(m, s, "comity-full")]["miss"] for m in other6 for s in seeds) / len(diffs_other6), 3),
        "mean_diff_pct": round(sum(diffs_other6) / len(diffs_other6), 3),
        "max_model_diff_pct": round(max(
            100.0 * sum(by_ms_rt[(m, s, "comity-full")]["miss"] - by_ms_rt[(m, s, "fixed-no-yield")]["miss"] for s in seeds) / len(seeds)
            for m in other6
        ), 3),
        "p_noninf_1pt": exact_wilcoxon_less([d - 1.0 for d in diffs_other6]),
    },
    "mobilenetv3_small": {
        "n_runs": len(diffs_mnv3),
        "no_yield_miss_pct": round(100.0 * sum(by_ms_rt[("mobilenetv3_small", s, "fixed-no-yield")]["miss"] for s in seeds) / len(seeds), 3),
        "comity_full_miss_pct": round(100.0 * sum(by_ms_rt[("mobilenetv3_small", s, "comity-full")]["miss"] for s in seeds) / len(seeds), 3),
        "mean_diff_pct": round(sum(diffs_mnv3) / len(diffs_mnv3), 3),
    },
    "h3_pratt_all27": (lambda diffs: (lambda n, n0, pairs: (lambda ranks: (lambda wp, wm, mw, vw: {
        "n_runs": n, "n_structural_zeros": n0, "W_pos": wp, "W_neg": wm,
        "z": round((wp - mw) / math.sqrt(vw), 4),
        "p_one_sided_pratt": 0.5 * math.erfc(-((wp - mw) / math.sqrt(vw)) / math.sqrt(2.0)),
    })(sum(ranks[k] for k in range(n) if pairs[k][2] > 0),
       sum(ranks[k] for k in range(n) if pairs[k][2] < 0),
       (n * (n + 1) - n0 * (n0 + 1)) / 4.0,
       (n * (n + 1) * (2 * n + 1) - n0 * (n0 + 1) * (2 * n0 + 1)) / 24.0))(
        [0.5 * (next(i for i in range(n) if pairs[i][0] == pairs[k][0]) + 1 +
                max(j for j in range(n) if pairs[j][0] == pairs[k][0]) + 1) for k in range(n)]
    ))(len(diffs), sum(1 for d in diffs if d == 0.0), sorted((abs(d), i, d) for i, d in enumerate(diffs))))(
        [(by_ms_rt[(m, s, "comity-full")]["dmiss15_mean"] - by_ms_rt[(m, s, "fixed-no-yield")]["dmiss15_mean"]) if m in ADMITTED7 else 0.0
         for m in ALL9 for s in seeds]
    ),
    "h1_model_cluster_admitted7": {
        "n_models": len(ADMITTED7),
        "models_lower": sum(1 for m in ADMITTED7 if sum(by_ms_rt[(m, s, "comity-full")]["dmiss15_mean"] - by_ms_rt[(m, s, "fixed-no-yield")]["dmiss15_mean"] for s in seeds) < 0),
        "p_exact_wilcoxon": 1.0 / (1 << len(ADMITTED7)),
    },
    "be_throughput_admitted7": be_admitted7,
    "platform_tl": {
        "power_model_range_w": [round(min(model_means.values()), 2), round(max(model_means.values()), 2)],
        "max_arm_delta_w": round(max_delta_tl, 2),
        "tj_peak_range_c": [round(min(tl_peaks), 1), round(max(tl_peaks), 1)],
        "gpu_mhz_run_mean_range": [round(min(r["gpu_mhz_mean"] for r in tl_rows), 1),
                                   round(max(r["gpu_mhz_mean"] for r in tl_rows), 1)],
    },
}

if T27 is not None:
    mnv3_p5 = {}
    for s in seeds:
        mnv3_p5[f"s{s}"] = {}
        for rt in ("fixed-no-yield", "noloop", "naive-stack", "comity-full"):
            with gzip.open(os.path.join(T27, f"mobilenetv3_small_{rt}_s{s}.json.gz")) as fh:
                tr = json.load(fh)
            slo = tr["slo"]
            p5 = [r for r in tr["records"] if r.get("phase") == 5]
            p1 = [r for r in tr["records"] if r.get("phase") == 1]
            mnv3_p5[f"s{s}"][rt] = {
                "p5_n": len(p5),
                "p5_yielding": sum(1 for r in p5 if r["cfg"].endswith("-y")),
                "p5_miss_pct": round(100.0 * sum(1 for r in p5 if r["dropped"] or r["lat"] > slo) / max(1, len(p5)), 2),
                "p1_miss_pct": round(100.0 * sum(1 for r in p1 if r["dropped"] or r["lat"] > slo) / max(1, len(p1)), 2),
            }
    out["timeline_exploratory"]["mobilenetv3_phase5_trace"] = mnv3_p5
elif os.path.exists(prev_path):
    prev_p5 = json.load(open(prev_path)).get("timeline_exploratory", {}).get("mobilenetv3_phase5_trace")
    if prev_p5:
        out["timeline_exploratory"]["mobilenetv3_phase5_trace"] = prev_p5


cell_plat = {}
for name, fn in (("alg_cells", "r27_alg_cells.jsonl"),
                 ("seg_cells", "r27_seg_cells.jsonl"),
                 ("drift_cells", "r27_drift_cells.jsonl")):
    crows = [json.loads(line) for line in open(os.path.join(R, fn)) if json.loads(line).get("arm") != "alone"]
    by_a = defaultdict(list)
    by_ma = defaultdict(list)
    for r in crows:
        if r.get("power_w") is not None:
            by_a[r["arm"]].append(r["power_w"])
            by_ma[(r["model"], r["arm"])].append(r["power_w"])
    arm_means = {a: sum(v) / len(v) for a, v in by_a.items()}
    models_here = sorted({m for m, _ in by_ma})
    ma_means = {k: sum(v) / len(v) for k, v in by_ma.items()}
    max_d = max(max(v for (m2, _), v in ma_means.items() if m2 == m) - min(v for (m2, _), v in ma_means.items() if m2 == m)
                for m in models_here)
    cell_plat[name] = {
        "power_arm_range_w": [round(min(arm_means.values()), 2), round(max(arm_means.values()), 2)],
        "power_max_run_w": round(max(r["power_w"] for r in crows if r.get("power_w") is not None), 2),
        "max_arm_delta_w": round(max_d, 2),
        "tj_max_window_c": round(max(r["temp_c"] for r in crows if r.get("temp_c") is not None), 1),
        "mem_mean_gb": round(sum(r["mem_used_mb"] for r in crows if r.get("mem_used_mb") is not None) / len(crows) / 1024.0, 2),
        "gpu_mhz_range": [round(min(r["gpu_mhz"] for r in crows if r.get("gpu_mhz")), 1),
                          round(max(r["gpu_mhz"] for r in crows if r.get("gpu_mhz")), 1)],
        "throttles": sum(1 for r in crows if r.get("throttle")),
        "clk_caps": sum(1 for r in crows if r.get("clk_cap")),
    }
    if name == "drift_cells":
        pll_rows = [r for r in crows if r["arm"] == "pll-grid"]
        cell_plat[name]["pll_updates_mean"] = round(sum(r.get("pll_updates", 0) for r in pll_rows) / len(pll_rows), 1)
        cell_plat[name]["pll_max_ms_mean"] = round(sum(r.get("pll_max_ms", 0.0) for r in pll_rows) / len(pll_rows), 2)
        cell_plat[name]["pll_max_ms_range"] = [round(min(r.get("pll_max_ms", 0.0) for r in pll_rows), 2),
                                               round(max(r.get("pll_max_ms", 0.0) for r in pll_rows), 2)]

out["cells_exploratory"] = cell_plat

with open(prev_path, "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=2)
print(json.dumps(out, indent=2))
