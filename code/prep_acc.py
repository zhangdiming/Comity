import json, os, random, sys, tarfile, urllib.request
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np

DL, OUT = sys.argv[1], sys.argv[2]
SYN = {"n01440764": 0, "n02102040": 217, "n02979186": 482, "n03000684": 491, "n03028079": 497,
       "n03394916": 566, "n03417042": 569, "n03425413": 571, "n03445777": 574, "n03888257": 701}
os.makedirs(f"{OUT}/inette", exist_ok=True); os.makedirs(f"{OUT}/coco", exist_ok=True)

with tarfile.open(f"{DL}/imagenette2-320.tgz") as tf:
    names = sorted(m.name for m in tf.getmembers() if m.isfile() and "/val/" in m.name and m.name.endswith(".JPEG"))
    for syn, idx in SYN.items():
        for k, n in enumerate([n for n in names if f"/val/{syn}/" in n][:50]):
            im = cv2.imdecode(np.frombuffer(tf.extractfile(n).read(), np.uint8), cv2.IMREAD_COLOR)
            h, w = im.shape[:2]; s = 256 / min(h, w)
            im = cv2.resize(im, (max(256, round(w * s)), max(256, round(h * s))), interpolation=cv2.INTER_AREA)
            h, w = im.shape[:2]; y, x = (h - 256) // 2, (w - 256) // 2
            cv2.imwrite(f"{OUT}/inette/{idx:03d}_{syn}_{k:02d}.jpg", im[y:y + 256, x:x + 256], [cv2.IMWRITE_JPEG_QUALITY, 90])
print("inette", len(os.listdir(f"{OUT}/inette")))

ann = json.load(open(f"{DL}/instances_val2017.json"))
has = {a["image_id"] for a in ann["annotations"] if not a["iscrowd"]}
cand = sorted(im["id"] for im in ann["images"] if max(im["width"], im["height"]) == 640 and im["id"] in has)
ids = sorted(random.Random(0).sample(cand, 500)); keep = set(ids)
info = {im["id"]: im for im in ann["images"]}
def fetch(i):
    o = f"{OUT}/coco/{i:012d}.jpg"
    if os.path.exists(o): return
    for k in range(30):
        try: raw = urllib.request.urlopen(f"http://images.cocodataset.org/val2017/{i:012d}.jpg", timeout=120).read(); break
        except Exception as e: print("retry", i, e, flush=True)
    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR); h, w = im.shape[:2]
    assert (w, h) == (info[i]["width"], info[i]["height"]), i
    cv2.imwrite(o, cv2.resize(im, (3 * w, 3 * h), interpolation=cv2.INTER_CUBIC), [cv2.IMWRITE_JPEG_QUALITY, 90])
with ThreadPoolExecutor(32) as ex: list(ex.map(fetch, ids))
sub = dict(images=[info[i] for i in ids], annotations=[a for a in ann["annotations"] if a["image_id"] in keep],
           categories=ann["categories"])
json.dump(sub, open(f"{OUT}/coco_val_subset.json", "w"))
print("coco", len(os.listdir(f"{OUT}/coco")), "annotations", len(sub["annotations"]))
