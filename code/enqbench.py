import time, numpy as np, cupy as cp
from edgert import Engine, Slot
for m in ["mobilenetv3_small", "yolo11n"]:
    eng = Engine(f"models/{m}_fp16.engine"); s = Slot(eng, 0)
    for _ in range(20): s.ctx.execute_async_v3(s.stream.ptr)
    s.stream.synchronize()
    t = time.perf_counter(); n = 100
    for _ in range(n): s.ctx.execute_async_v3(s.stream.ptr)
    t1 = time.perf_counter(); s.stream.synchronize(); t2 = time.perf_counter()
    print(f"{m}: enqueue {(t1-t)/n*1e3:.2f} ms/call, gpu {(t2-t)/n*1e3:.2f} ms/iter")

    g = cp.cuda.Stream(non_blocking=True)
    s.ctx.execute_async_v3(g.ptr); g.synchronize()
    g.begin_capture(); s.ctx.execute_async_v3(g.ptr); graph = g.end_capture()
    graph.launch(g); g.synchronize()
    t = time.perf_counter()
    for _ in range(n): graph.launch(g)
    t1 = time.perf_counter(); g.synchronize(); t2 = time.perf_counter()
    print(f"{m}: graph launch {(t1-t)/n*1e3:.3f} ms/call, gpu {(t2-t)/n*1e3:.2f} ms/iter")
