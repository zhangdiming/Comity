import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def check_candidate(fixed, table, rate, bucket, measure, threshold):

    current = table[bucket(rate)]
    low_rate = round(0.85 * rate, 1)
    low = table[bucket(low_rate)]
    fixed_miss = measure(fixed, rate)
    active_miss = fixed_miss if current == fixed else measure(current, rate)
    low_miss = None
    if low != current:
        low_miss = measure(low, low_rate)
    return dict(fixed=fixed, active=current, lower=low, rate=rate, lower_rate=low_rate,
                fixed_miss=fixed_miss, active_miss=active_miss, lower_miss=low_miss,
                threshold=threshold, passed=all(0 <= m < threshold for m in
                    (fixed_miss, active_miss) + (() if low_miss is None else (low_miss,))))


def main():
    subprocess.run(["md5sum", "--quiet", "-c", "results/md5_queue30.txt"], check=True)
    frozen = json.loads(Path("results/r30_calib.json").read_text())
    model = "mobilenetv3_small"
    row = frozen["admission"][model]
    clocks = subprocess.check_output(["bash", "clocks.sh"], text=True).strip()
    if clocks != frozen["clocks"]:
        raise RuntimeError("Clock settings differ from R30")
    shm = Path("/dev/shm")
    prefixes = ("eatp_", "eabusy_", "eahint_")
    if any(p.name.startswith(prefixes) for p in shm.iterdir()):
        raise RuntimeError("Existing probe records present. Leave them undisturbed.")
    import with_ext2
    with_ext2.edgert.MODELS.update(with_ext2.EXT2)
    import calib_r30 as base

    neighbour = base.TIGHT_NEIGH["lat_t1"]
    engines = {}
    for stem in (model + "_fp16", neighbour.split(":")[0]):
        path = Path("models", stem + ".engine")
        engines[path.name] = hashlib.md5(path.read_bytes()).hexdigest()
    seed = 3000 + base.ALL9.index(model)
    spec = base.spec_of(model)
    eng = base.Engine(f"models/{model}_fp16.engine")
    images, _ = base.load_images(spec["task"])
    slo = base.SLO[spec["task"]]
    rows, _, cells = base.charac2(model)
    profile = base.profile2(rows, row["sat_1020"])
    g = {k: v["g"] for k, v in profile.items()}
    ytable = {load: base.yield_config2(cells[("lat_gpu", load)], base.YP[spec["task"]])
              for load in base.LOADS}
    if {str(k): cfg.key() for k, cfg in ytable.items()} != row["ytable"]:
        raise RuntimeError("Selected configurations differ from R30")
    cfg = base.parse(row["fixed_cfg"])
    configs = {c.key(): c for c in [cfg, *ytable.values()]}
    tel = base.Telemetry().start()
    rng = base.np.random.default_rng(seed)
    hints = base.yieldrt11.Hints11(pll_on=False, j_adapt=False, backend="c", active_gate=True)
    pipe = base.yieldrt11.YieldPipeline11(eng, spec, cfg, slo=slo, margin=base.MARGIN*slo,
                                        occ=g, sat=row["sat_dvfs"], hints=hints)
    pipe.yield_on = pipe.budget_on = False
    record = dict(model=model, neighbour=neighbour, seed=seed, slo_s=slo, clocks=clocks,
                  engines=engines, started=time.strftime("%F %T %Z"), warm_s=1.5, duration_s=6,
                  kind="post-run verification", measurements=[])
    child = subprocess.Popen([sys.executable, "cotenant_hint.py", neighbour],
                             stdout=subprocess.DEVNULL)
    probe = shm / f"eatp_{child.pid}"

    def measure(key, rate):
        pipe.set_config(configs[key])
        pipe.yield_on = False
        base.measure(pipe, images, rate, slo, 1.5, tel, rng)
        before = probe.stat().st_size
        stats = base.measure(pipe, images, rate, slo, 6.0, tel, rng)
        releases = (probe.stat().st_size - before) // 56
        if child.poll() is not None or releases < 350 or not stats["sent"] or stats["done"] != stats["sent"]:
            raise RuntimeError("Incomplete co-location or request records")
        record["measurements"].append(dict(config=key, rate=rate, neighbour_releases=releases,
                                           **stats))
        return stats["miss"]

    try:
        time.sleep(6)
        if child.poll() is not None or not probe.is_file():
            raise RuntimeError("Reference neighbour did not start")
        record["decision"] = check_candidate(
            cfg.key(), {k: v.key() for k, v in ytable.items()}, row["lam_op"],
            lambda rate: base.load_bucket(rate, row["sat_dvfs"]), measure, base.HEADROOM_THRESH)
    finally:
        if child.poll() is None:
            child.terminate()
        child.wait()
        tel.stop()
        pipe.stop()
        for prefix in prefixes:
            (shm / f"{prefix}{child.pid}").unlink(missing_ok=True)
    print("R31_RESULT " + json.dumps(record, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
