import os, torch, timm
from ultralytics import YOLO
os.makedirs("models", exist_ok=True)
p = YOLO("yolo11n-seg.pt").export(format="onnx", imgsz=640, dynamic=False, batch=1, simplify=True, opset=17)
os.replace(p, "models/yolo11n_seg.onnx")
m = timm.create_model("deit_tiny_patch16_224", pretrained=True).eval()
torch.onnx.export(m, torch.randn(1, 3, 224, 224), "models/deit_tiny.onnx", input_names=["images"], output_names=["logits"],
                  opset_version=17, dynamo=False)
print("ok")
