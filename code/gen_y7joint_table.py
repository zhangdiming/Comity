import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
R = next(d for d in (os.path.join(HERE, "results"), os.path.join(HERE, "..", "code", "results"),
                     os.path.join(HERE, "..", "..", "..", "..", "code", "results")) if os.path.isdir(d))
J = json.load(open(f"{R}/y7_joint_exploratory.json"))["joint"]
NAME = dict(deit_tiny="DeiT-Tiny", efficientnet_lite0="EfficientNet-L0", mobilenetv3_small="MobileNetV3-S", yolo11n="YOLO11n",
            yolo11n_seg="YOLO11n-seg", yolov8n="YOLOv8n", yolov8s="YOLOv8s", yolo11s="YOLO11s")
ORDER = ("yolo11n", "yolov8n", "yolo11n_seg", "mobilenetv3_small", "efficientnet_lite0", "deit_tiny", None, "yolov8s", "yolo11s")


def miss(x):
    s = f"{100 * x:.2f}"
    return f"\\textbf{{{s}}}" if x > 0.02 else s


for m in ORDER:
    if m is None: print("\\midrule"); continue
    cells = []
    for L in ("0.35", "0.6", "0.8"):
        no, yes = J[m][L]["no"], J[m][L]["yes"]
        cells += [f"{no['ct_p99']:.2f}", f"{yes['ct_p99']:.2f}", miss(no["miss"]), miss(yes["miss"])]
    print(f"{NAME[m]} & " + " & ".join(cells) + "\\\\")
