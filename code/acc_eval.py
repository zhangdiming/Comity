import glob, json, os, sys, threading, time
import cv2
import numpy as np
import edgert
from edgert import Engine, Pipeline, Request, Config, spec_of, PLACEMENTS

UP = 3.0
MAXDET = 100


def rle(mask):

    v = np.asfortranarray(mask).reshape(-1, order="F").astype(np.uint8)
    d = np.flatnonzero(np.diff(v)) + 1
    runs = np.diff(np.concatenate([[0], d, [v.size]]))
    counts = runs.tolist() if v[0] == 0 else [0] + runs.tolist()
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": counts}


def det_post(y, spec, meta):
    out = edgert._orig_postprocess(y, spec, meta, conf=0.001)
    o = np.argsort(-np.array(out["conf"]))[:MAXDET] if out["conf"] else []
    return {"boxes": [[v / UP for v in out["boxes"][i]] for i in o], "cls": [out["cls"][i] for i in o],
            "conf": [out["conf"][i] for i in o]}


def seg_post(ys, spec, meta, conf=0.001, iou=0.45, nm=32):

    pred, protos = (ys[0], ys[1]) if ys[0].ndim == 3 else (ys[1], ys[0])
    pred = pred.reshape(pred.shape[-2], pred.shape[-1]).T
    nc = pred.shape[1] - 4 - nm
    scores = pred[:, 4:4 + nc]; cls = scores.argmax(1); sc = scores[np.arange(len(cls)), cls]
    k = sc > conf; boxes, sc, cls, coef = pred[k, :4], sc[k], cls[k], pred[k, 4 + nc:]
    if len(sc) == 0: return {"boxes": [], "cls": [], "conf": [], "rle": []}
    xywh = boxes.copy(); xywh[:, 0] -= xywh[:, 2] / 2; xywh[:, 1] -= xywh[:, 3] / 2
    keep = np.array(cv2.dnn.NMSBoxesBatched(xywh.tolist(), sc.tolist(), cls.tolist(), conf, iou)).reshape(-1)
    keep = keep[np.argsort(-sc[keep])][:MAXDET]
    ph, pw = protos.shape[-2:]; s = spec["size"]; r, left, top = meta
    w0, h0 = int(s - 2 * left), int(s - 2 * top)
    x0, y0 = int(round(left * pw / s)), int(round(top * ph / s))
    m = (coef[keep] @ protos.reshape(nm, -1)).reshape(-1, ph, pw)[:, y0:ph - y0, x0:pw - x0]
    b = xywh[keep].copy(); b[:, 0] = (b[:, 0] - left) / r; b[:, 1] = (b[:, 1] - top) / r; b[:, 2:] /= r; b /= UP
    out = {"boxes": np.round(b, 2).tolist(), "cls": cls[keep].tolist(), "conf": np.round(sc[keep], 4).tolist(), "rle": []}
    for i in range(len(keep)):
        mk = cv2.resize(1 / (1 + np.exp(-m[i])), (w0, h0), interpolation=cv2.INTER_LINEAR) > 0.5
        bx, by, bw, bh = b[i]; crop = np.zeros_like(mk)
        crop[max(int(by), 0):int(np.ceil(by + bh)), max(int(bx), 0):int(np.ceil(bx + bw))] = True
        out["rle"].append(rle(mk & crop))
    return out


def post(y, spec, meta, conf=0.25, iou=0.45):
    if spec["task"] == "cls":
        z = y.reshape(-1).astype(np.float64); return {"top5": np.argsort(-z)[:5].tolist()}
    return seg_post(y, spec, meta) if spec["task"] == "seg" else det_post(y, spec, meta)


if __name__ == "__main__":
    model = sys.argv[1]; spec = spec_of(model); eng = Engine(f"models/{model}_fp16.engine")
    files = sorted(glob.glob("data/acc/inette/*.jpg" if spec["task"] == "cls" else "data/acc/coco/*.jpg"))
    imgs = [np.fromfile(f, np.uint8) for f in files]; names = [os.path.basename(f)[:-4] for f in files]
    edgert._orig_postprocess = edgert.postprocess; edgert.postprocess = post
    pipe = Pipeline(eng, spec, Config("cpu", 1, 2))
    with open(f"results/acc_{model}.jsonl", "w") as f:
        for p in PLACEMENTS:
            ok, why = pipe.admissible(Config(p, 1, 2))
            if not ok: print(model, p, "not admissible:", why, flush=True); continue
            pipe.set_config(Config(p, 1, 2)); res, done = {}, threading.Semaphore(0)
            pipe.on_done = lambda r: (res.__setitem__(r.rid, r.result), done.release())
            t0 = time.perf_counter()
            for i, b in enumerate(imgs): pipe.submit(Request(i, 0, b, time.perf_counter()))
            for _ in imgs: done.acquire()
            for i, n in enumerate(names):
                f.write(json.dumps(dict(model=model, placement=p, image=n, out=json.loads(res[i]))) + "\n")
            print(model, p, len(imgs), "images", round(time.perf_counter() - t0, 1), "s", flush=True)
    pipe.stop()
