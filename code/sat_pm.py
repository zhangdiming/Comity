import argparse, json, re, subprocess
from edgert import Engine, Pipeline, Config, spec_of
from run import load_images
from breakdown import saturate
from scenario import charac, saturation

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--expect", required=True, help="e.g. 15W")
    a = ap.parse_args()
    pm = subprocess.run(["nvpmodel", "-q", "--verbose"], capture_output=True, text=True).stdout
    lim = [re.search(r"REAL_VAL: (\S+) CONF_VAL: (\S+)", l).groups() for l in pm.splitlines() if "ARG MAX_FREQ" in l]
    if f"NV Power Mode: {a.expect}" not in pm or not lim or any(int(r) != int(c) for r, c in lim):
        raise SystemExit(f"the limits of {a.expect} are not in force: {lim}")
    spec = spec_of(a.model); eng = Engine(f"models/{a.model}_fp16.engine"); imgs, _ = load_images(spec["task"])
    main = json.load(open(f"results/breakdown_{a.model}.json"))["ladder"]
    res = dict(model=a.model, pm=a.expect, sat_main=saturation(charac(a.model)[0]), ladder={})
    for name, cfg in (("+gpu-resize", Config("gpur", 4, 5)), ("+gpu-decode", Config("gpud", 4, 5))):
        res["ladder"][name] = saturate(lambda: Pipeline(eng, spec, cfg, drop_late=False, use_graph=True), imgs)
        print(name, res["ladder"][name], "main", main[name], flush=True)
    best = max(v["rps"] for v in res["ladder"].values()); best_main = max(main[k]["rps"] for k in res["ladder"])
    res.update(best_rps=best, best_rps_main=best_main, ratio=best / best_main, sat=round(res["sat_main"] * best / best_main, 1))
    json.dump(res, open(f"results/sat_pm{a.expect}_{a.model}.json", "w"), indent=1, default=float)
    print(json.dumps(res, default=float), flush=True)
