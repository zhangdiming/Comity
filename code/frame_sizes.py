import collections, glob, json, os, random
import cv2

def stats(files):
    c = collections.Counter()
    for f in files:
        im = cv2.imread(f, cv2.IMREAD_UNCHANGED); h, w = im.shape[:2]
        c[f"{max(w, h)}x{min(w, h)}"] += 1
    n = len(files)
    return {"n": n, "mean_bytes": sum(os.path.getsize(f) for f in files) / n,
            "by_size": {k: {"count": v, "share": v / n} for k, v in c.most_common()}}

files = sorted(glob.glob("data/frames/*.jpg"))
req = list(files); random.Random(0).shuffle(req); req = req[:200]
out = {"all_frames": stats(files), "request_set": stats(req)}
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/frame_sizes.json", "w"), indent=1)
for k, v in out.items():
    top = list(v["by_size"].items())[:4]
    print(k, v["n"], round(v["mean_bytes"] / 1e6, 3), "MB", [(s, d["count"], round(d["share"] * 100, 1)) for s, d in top])
