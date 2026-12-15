import os, sys, time
import cupy as cp
from edgert import Engine
print("pipe", os.environ.get("CUDA_MPS_PIPE_DIRECTORY"), "prio", os.environ.get("CUDA_MPS_CLIENT_PRIORITY"), flush=True)
a = cp.ones((1 << 20,), cp.float32); s = float((a * 2).sum()); print("cupy ok", s, flush=True)
eng = Engine("models/yolo11n_fp16.engine"); print("engine ok", type(eng).__name__, flush=True)
time.sleep(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)
