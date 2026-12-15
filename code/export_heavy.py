import os
from ultralytics import YOLO
from build_engines import build, to_fp16
os.makedirs("models", exist_ok=True)
for name in ("yolo11s", "yolov8s"):
    if not os.path.exists(f"models/{name}.onnx"):
        p = YOLO(f"{name}.pt").export(format="onnx", imgsz=640, dynamic=False, batch=1, simplify=True, opset=17)
        os.replace(p, f"models/{name}.onnx")
    to_fp16(f"models/{name}.onnx", f"models/{name}_fp16.onnx")
    build(f"models/{name}_fp16.onnx", f"models/{name}_fp16.engine", 640)
print("ok")
