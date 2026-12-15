import os, json, random, io, urllib.request
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np
from huggingface_hub import HfApi
R = "https://huggingface.co/datasets/Voxel51/CottonWeedDet12/resolve/main/"
files = sorted(f for f in HfApi().list_repo_files("Voxel51/CottonWeedDet12", repo_type="dataset") if f.startswith("data/"))
random.Random(0).shuffle(files)
held, train = files[:600], files[600:2400]
samples = {s["filepath"]: s for s in json.load(urllib.request.urlopen(R + "samples.json"))["samples"]}
classes = sorted({d["label"] for s in samples.values() for d in s["ground_truth"]["detections"]})
json.dump(dict(classes=classes, heldout=held, train=train), open("cwd_split.json", "w"))

def fetch(args):
    f, split = args
    stem = os.path.splitext(os.path.basename(f))[0]; img_p = f"cwd/images/{split}/{stem}.jpg"
    if os.path.exists(img_p): return
    b = urllib.request.urlopen(R + f, timeout=120).read()
    im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR); h, w = im.shape[:2]; s = 1280 / max(h, w)
    cv2.imwrite(img_p, cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 92])
    with open(f"cwd/labels/{split}/{stem}.txt", "w") as o:
        for d in samples[f]["ground_truth"]["detections"]:
            x, y, bw, bh = d["bounding_box"]
            o.write(f"{classes.index(d['label'])} {x + bw / 2:.6f} {y + bh / 2:.6f} {bw:.6f} {bh:.6f}\n")

jobs = [(f, "train") for f in train[:1500]] + [(f, "val") for f in train[1500:1800]] + [(f, "test") for f in held]
for sp in ("train", "val", "test"):
    os.makedirs(f"cwd/images/{sp}", exist_ok=True); os.makedirs(f"cwd/labels/{sp}", exist_ok=True)
with ThreadPoolExecutor(16) as ex:
    for i, _ in enumerate(ex.map(fetch, jobs)):
        if i % 100 == 0: print(i, flush=True)
open("cwd/data.yaml", "w").write(f"path: {os.path.abspath('cwd')}\ntrain: images/train\nval: images/val\ntest: images/test\nnames: {json.dumps(dict(enumerate(classes)))}\n")
print("DLDONE", classes)
