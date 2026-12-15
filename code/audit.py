import json, sys, threading, random, time
import numpy as np
from edgert import Engine, Pipeline, SyncRuntime, Request, Config, spec_of, PLACEMENTS
from run import load_images


def run_sync(eng, spec, imgs):
    rt = SyncRuntime(eng, spec, True); out = []
    for i, b in enumerate(imgs):
        r = Request(i, 0, b, time.perf_counter()); rt.run(r); out.append(r.result)
    return out


def run_pipe(pipe, imgs, cfg_for):
    res, done = {}, threading.Semaphore(0)
    pipe.on_done = lambda r: (res.__setitem__(r.rid, (r.result, r.cfg.key())), done.release())
    for i, b in enumerate(imgs):
        cfg = cfg_for(i)
        if cfg != pipe.cfg:


            while pipe.queue_len(): time.sleep(0.0002)
            pipe.set_config(cfg)
        pipe.submit(Request(i, 0, b, time.perf_counter()))
    for _ in imgs: done.acquire()
    return [res[i] for i in range(len(imgs))]


def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax2, bx2) - max(a[0], b[0])); ih = max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih; return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def compare(x, y, task):
    if x == y: return dict(identical=True, agree=True, diff=0.0)
    X, Y = json.loads(x), json.loads(y)
    if task == "cls":
        return dict(identical=False, agree=X["top5"][0] == Y["top5"][0],
                    diff=float(abs(X["p"][0] - Y["p"][0])))

    used, m = set(), 0
    for bx, cx in zip(X["boxes"], X["cls"]):
        for j, (by, cy) in enumerate(zip(Y["boxes"], Y["cls"])):
            if j not in used and cx == cy and iou(bx, by) >= 0.5: used.add(j); m += 1; break
    n = max(len(X["boxes"]), len(Y["boxes"]))
    return dict(identical=False, agree=m == len(X["boxes"]) == len(Y["boxes"]), diff=float(1 - m / n) if n else 0.0)


def _agg(cs):
    return dict(identical=sum(c["identical"] for c in cs), agree=sum(c["agree"] for c in cs),
                max_diff=max(c["diff"] for c in cs), mean_diff=float(np.mean([c["diff"] for c in cs])))


if __name__ == "__main__":
    model = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    spec = spec_of(model); eng = Engine(f"models/{model}_fp16.engine"); imgs, names = load_images(spec["task"], n)
    A1 = run_sync(eng, spec, imgs); A2 = run_sync(Engine(f"models/{model}_fp16.engine"), spec, imgs)
    pipe = Pipeline(eng, spec, Config("cpu", 1, 2)); rng = random.Random(0)
    report = dict(model=model, n=len(imgs), static_vs_static=sum(a == b for a, b in zip(A1, A2)))
    places = [p for p in PLACEMENTS if pipe.admissible(Config(p, 1, 2))[0]]
    for p in places:
        B = run_pipe(pipe, imgs, lambda i: Config(p, 1, 2))

        Cs = run_pipe(pipe, imgs, lambda i: Config(rng.choice(places), rng.randint(1, 5), rng.randint(1, 6)))
        same = [c for c, (res, key) in enumerate(Cs) if key.startswith(p + "-")]
        report[p] = dict(
            ref_vs_static=_agg([compare(A1[i], B[i][0], spec["task"]) for i in range(len(imgs))]),
            switching_same_placement=dict(n=len(same), identical=sum(Cs[i][0] == B[i][0] for i in same),
                                          configs=len({Cs[i][1] for i in same})),
            concurrent_w5=dict(identical=sum(a[0] == b[0] for a, b in zip(run_pipe(pipe, imgs, lambda i: Config(p, 5, 6)), B))))
    pipe.stop()
    json.dump(report, open(f"results/audit_{model}.json", "w"), indent=1); print(json.dumps(report, indent=1))
