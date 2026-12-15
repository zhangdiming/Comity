import os, torch, timm
os.makedirs("models", exist_ok=True)
for name, tm in [("mobilenetv3_small", "mobilenetv3_small_100"), ("efficientnet_lite0", "tf_efficientnet_lite0")]:
    m = timm.create_model(tm, pretrained=True).eval()
    cfg = m.pretrained_cfg; size = cfg["input_size"][1]
    x = torch.randn(1, 3, size, size)
    torch.onnx.export(m, x, f"models/{name}.onnx", input_names=["images"], output_names=["logits"],
                      dynamic_axes={"images": {0: "b"}, "logits": {0: "b"}}, opset_version=17, dynamo=False)
    print(name, size, cfg["mean"], cfg["std"])
from ultralytics import YOLO
for name in ["yolov8n", "yolo11n"]:
    p = YOLO(f"{name}.pt").export(format="onnx", imgsz=640, dynamic=False, batch=1, simplify=True, opset=17)
    os.replace(p, f"models/{name}.onnx"); print(name, "ok")
