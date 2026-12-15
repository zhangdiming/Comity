import json, os, time
import y7_rule

OUT = os.path.join(y7_rule.R, "r24_check.json")

if __name__ == "__main__":
    if os.path.exists(OUT): raise SystemExit(f"{OUT} exists; the decision is made once")
    d = y7_rule.decide("yolov8n_seg")
    json.dump(dict(RATIO=y7_rule.RATIO, MISS=y7_rule.MISS, written=time.strftime("%F %T %Z"), yolov8n_seg=d), open(OUT, "w"), indent=1)
    print(d)
