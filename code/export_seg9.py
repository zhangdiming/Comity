import os
from ultralytics import YOLO
from build_engines import build, to_fp16

p = YOLO("yolov8n-seg.pt").export(format="onnx", imgsz=640, dynamic=False, batch=1, simplify=True, opset=17)
os.replace(p, "models/yolov8n_seg.onnx")
to_fp16("models/yolov8n_seg.onnx", "models/yolov8n_seg_fp16.onnx")
build("models/yolov8n_seg_fp16.onnx", "models/yolov8n_seg_fp16.engine", 640)
print("yolov8n_seg ok")
