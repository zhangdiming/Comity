import collections, json, sys
import numpy as np

FEATURES = ["cpu_other", "gpu_ext", "mem_avail_gb", "load", "dec_share", "l_gpud_ms"]


def model_profile(rows):
    nom = [r for r in rows if r["cond"] == "nominal" and r["w"]]
    lo = min(r["rate"] for r in nom)
    prof = {p: dict(w=np.median([r["w"] for r in nom if r["placement"] == p and r["rate"] == lo]),
                    l=np.median([r["l"] for r in nom if r["placement"] == p and r["rate"] == lo])) for p in ("cpu", "gpud")}
    sat = max(r["rate"] for r in nom if r["miss"] < 0.02)

    own_gpu = np.median([r["gpu_load"] for r in nom if r["rate"] == lo]) / lo
    return dict(sat=sat, dec_share=prof["gpud"]["w"] / prof["cpu"]["w"], l_gpud_ms=prof["gpud"]["l"] * 1e3, own_gpu=own_gpu)


def features(tel, lam, prof):
    return [tel.get("cpu_other", 0.0), max(tel.get("gpu_load", 0.0) - prof["own_gpu"] * lam, 0.0),
            tel.get("mem_avail_mb", 4000) / 1000, lam / prof["sat"], prof["dec_share"], prof["l_gpud_ms"]]


def train(files, unseen_files=(), out="results/learned_trees.json", max_depth=4):
    from sklearn.tree import DecisionTreeClassifier
    rows = [json.loads(l) for f in files for l in open(f)]
    by_model = collections.defaultdict(list)
    for r in rows: by_model[r["model"]].append(r)
    samples = []
    for m, rs in by_model.items():
        prof = model_profile(rs); cells = collections.defaultdict(list)
        for r in rs: cells[(r["cond"], r["rate"])].append(r)
        for (cond, rate), cs in cells.items():
            best = min(cs, key=lambda r: (round(r["miss"], 3), r["p95"] or 1e9))
            tel = dict(cpu_other=np.median([r["cpu_other"] for r in cs]), gpu_load=np.median([r["gpu_load"] for r in cs]),
                       mem_avail_mb=np.median([r["mem_avail_mb"] for r in cs]))
            samples.append((m, features(tel, rate, prof), best["cfg"]))

    unseen = collections.defaultdict(list)
    for f in unseen_files:
        for l in open(f):
            r = json.loads(l)
            if r["cond"] == "nominal": unseen[r["model"]].append(r)
    trees = {}
    for held in list(by_model) + list(unseen):
        X = [s[1] for s in samples if s[0] != held]; y = [s[2] for s in samples if s[0] != held]
        clf = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=2, random_state=0).fit(X, y)
        t = clf.tree_
        trees[held] = dict(feature=t.feature.tolist(), threshold=t.threshold.tolist(), left=t.children_left.tolist(),
                           right=t.children_right.tolist(), label=[clf.classes_[int(np.argmax(v))] for v in t.value[:, 0]],
                           profile={k: float(v) for k, v in model_profile(by_model.get(held) or unseen[held]).items()},
                           n_train=len(X), train_acc=float(clf.score(X, y)), n_leaves=int(clf.get_n_leaves()))
        print(held, "train samples", len(X), "leaves", clf.get_n_leaves(), "train acc %.2f" % clf.score(X, y))
    json.dump(trees, open(out, "w"), indent=1)


class LearnedController:
    name = "learned"

    def __init__(self, model, path="results/learned_trees.json", dwell=2.0):
        self.t = json.load(open(path))[model]; self.prof = self.t["profile"]; self.dwell = dwell
        self.cur = None; self.t_switch = -1e9; self.log = []; self.mask_counts = {}

    def predict(self, x):
        n = 0
        while self.t["left"][n] != -1:
            n = self.t["left"][n] if x[self.t["feature"][n]] <= self.t["threshold"][n] else self.t["right"][n]
        return self.t["label"][n]

    def __call__(self, st):
        from edgert import Config
        p, w, d = self.predict(features(st["tel"], st["lam"], self.prof)).split("-")
        cfg = Config(p, int(w[1:]), int(d[1:]))
        if self.cur is None or (cfg != self.cur and st["now"] - self.t_switch >= self.dwell):
            if self.cur is not None: self.log.append((round(st["now"], 2), "switch", self.cur.key(), cfg.key()))
            self.cur, self.t_switch = cfg, st["now"]
        return self.cur


if __name__ == "__main__" and sys.argv[1] == "train":

    args = sys.argv[2:]; i = args.index("--unseen") if "--unseen" in args else len(args)
    train(args[:i], args[i + 1:])
