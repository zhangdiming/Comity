import glob, os, cv2
os.makedirs("data/frames", exist_ok=True)
for f in sorted(glob.glob("data/cwd12/data/*.jpg")):
    o = "data/frames/" + os.path.basename(f)
    if os.path.exists(o): continue
    im = cv2.imread(f); h, w = im.shape[:2]; s = 1920 / max(h, w)
    cv2.imwrite(o, cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])
print(len(os.listdir("data/frames")))
