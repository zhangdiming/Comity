import os
from ultralytics import YOLO
for name in ["yolov8n", "yolo11n"]:
    p = YOLO(f"{name}.pt").export(format="onnx", imgsz=640, dynamic=False, batch=1, simplify=True, opset=17)
    os.replace(p, f"models/{name}.onnx"); print(name, "ok")
