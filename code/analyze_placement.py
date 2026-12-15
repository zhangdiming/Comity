import collections, glob, gzip, json, os, sys
from multiprocessing import Pool

TESTS = {"main": "traces_r4", "heldout": "traces_heldout", "heavy": "traces_heavy", "duty": "traces_duty",
         "yield1": "traces_yield", "yield2": "traces_yield3", "yield3": "traces_lead", "yield4": "traces_unseen",
         "yield5": "traces_y7"}
MODELS = ("yolo11n_seg", "yolo11n", "yolov8n", "deit_tiny", "efficientnet_lite0", "mobilenetv3_small", "yolov8s", "yolo11s")
DET = ("yolo11n_seg", "yolo11n", "yolov8n", "yolov8s", "yolo11s")


def one(path):
    base = os.path.basename(path)[:-len(".json.gz")]
    model = next(m for m in MODELS if base.startswith(m + "_"))
    arm = base[len(model) + 1:].rsplit("_s", 1)[0]
    d = json.load(gzip.open(path))
    c = collections.Counter(r["cfg"].split("-")[0] for r in d["records"] if not r["dropped"] and r.get("cfg"))
    return model, arm, dict(c)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    out = {}
    with Pool(8) as pool:
        for t, d in TESTS.items():
            files = [f for f in sorted(glob.glob(f"{here}/{d}/*_s*.json.gz")) if "thermal" not in f]
            acc = collections.defaultdict(lambda: {"det": collections.Counter(), "all": collections.Counter()})
            for model, arm, c in pool.map(one, files):
                acc[arm]["all"].update(c)
                if model in DET: acc[arm]["det"].update(c)
            out[t] = {arm: {g: {p: round(n / max(sum(x.values()), 1), 4) for p, n in sorted(x.items())} for g, x in v.items()}
                      for arm, v in sorted(acc.items())}
            print(t, json.dumps(out[t]), flush=True)
    json.dump(out, open(f"{here}/results/placement_share.json", "w"), indent=1)
