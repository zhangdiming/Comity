import sys, time, tensorrt as trt
L = trt.Logger(trt.Logger.WARNING)
def build(onnx_path, out, size, fp16=True, maxb=4):
    b = trt.Builder(L); net = b.create_network(0); p = trt.OnnxParser(net, L)
    assert p.parse_from_file(onnx_path), [p.get_error(i) for i in range(p.num_errors)]
    cfg = b.create_builder_config()
    if net.get_input(0).shape[0] == -1:
        prof = b.create_optimization_profile(); n = net.get_input(0).name
        prof.set_shape(n, (1, 3, size, size), (1, 3, size, size), (maxb, 3, size, size)); cfg.add_optimization_profile(prof)
    t = time.time(); s = b.build_serialized_network(net, cfg)
    open(out, "wb").write(s); print(out, f"{time.time()-t:.0f}s", s.nbytes // 1024, "KB")
def to_fp16(src, dst):

    import onnx
    from onnxconverter_common import float16
    import onnxslim
    m = onnxslim.slim(onnx.load(src))
    m = float16.convert_float_to_float16(m, keep_io_types=True)
    onnx.save(m, dst)

if __name__ == "__main__":
    todo = sys.argv[1:]
    for name, size in [("mobilenetv3_small", 224), ("efficientnet_lite0", 224), ("yolov8n", 640), ("yolo11n", 640),
                       ("yolo11n_seg", 640), ("deit_tiny", 224)]:
        if todo and name not in todo: continue
        to_fp16(f"models/{name}.onnx", f"models/{name}_fp16.onnx")
        build(f"models/{name}_fp16.onnx", f"models/{name}_fp16.engine", size)
        if name in ("yolov8n",): build(f"models/{name}.onnx", f"models/{name}_fp32.engine", size)
