import collections, contextlib, io, json, os, sys
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as M

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
ANN = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "data/acc/coco_val_subset.json")
CLS = ("mobilenetv3_small", "efficientnet_lite0", "deit_tiny"); DET = ("yolo11n", "yolov8n"); SEG = ("yolo11n_seg",)


def rows(model):
    by = collections.defaultdict(dict)
    for r in map(json.loads, open(f"{R}/acc_{model}.jsonl")): by[r["placement"]][r["image"]] = r["out"]
    return by


def decode(rle, h, w):

    H, W = rle["size"]; v = np.zeros(H * W, np.uint8); pos, val = 0, 0
    for c in rle["counts"]:
        if val: v[pos:pos + c] = 1
        pos += c; val ^= 1
    return v.reshape((W, H)).T[:h, :w]


def coco_ap(gt, dets, iou):
    if not dets: return dict(ap=0.0, ap50=0.0)
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(dets); e = COCOeval(gt, dt, iou); e.params.imgIds = sorted(gt.getImgIds()); e.evaluate(); e.accumulate(); e.summarize()
    return dict(ap=float(e.stats[0]), ap50=float(e.stats[1]))


if __name__ == "__main__":
    S = {}
    for m in CLS:
        if not os.path.exists(f"{R}/acc_{m}.jsonl"): continue
        by = rows(m); ref = by.get("cpu") or next(iter(by.values()))
        S[m] = {p: dict(n=len(x), top1=float(np.mean([o["top5"][0] == int(k.split("_")[0]) for k, o in x.items()])),
                        top5=float(np.mean([int(k.split("_")[0]) in o["top5"] for k, o in x.items()])),
                        agree_top1_cpu=float(np.mean([o["top5"][0] == ref[k]["top5"][0] for k, o in x.items()])))
                for p, x in sorted(by.items())}
    if any(os.path.exists(f"{R}/acc_{m}.jsonl") for m in DET + SEG):
        with contextlib.redirect_stdout(io.StringIO()): gt = COCO(ANN)
        cats = sorted(gt.getCatIds()); size = {i: (im["height"], im["width"]) for i, im in gt.imgs.items()}
        for m in DET + SEG:
            if not os.path.exists(f"{R}/acc_{m}.jsonl"): continue
            S[m] = {}
            for p, x in sorted(rows(m).items()):
                box, seg = [], []
                for k, o in x.items():
                    i = int(k); h, w = size[i]
                    for j, (b, c, s) in enumerate(zip(o["boxes"], o["cls"], o["conf"])):
                        box.append(dict(image_id=i, category_id=cats[c], bbox=[float(v) for v in b], score=float(s)))
                        if m in SEG:
                            r = M.encode(np.asfortranarray(decode(o["rle"][j], h, w))); r["counts"] = r["counts"].decode()
                            seg.append(dict(image_id=i, category_id=cats[c], segmentation=r, score=float(s)))
                S[m][p] = dict(n=len(x), box=coco_ap(gt, box, "bbox"), **({"mask": coco_ap(gt, seg, "segm")} if m in SEG else {}))
    for m, d in S.items():
        print(m, {p: {k: (round(v, 4) if isinstance(v, float) else {q: round(z, 4) for q, z in v.items()} if isinstance(v, dict) else v)
                      for k, v in x.items()} for p, x in d.items()})
    json.dump(S, open(f"{R}/acc_summary.json", "w"), indent=1)
