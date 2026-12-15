import os, sys, time, multiprocessing as mp


def _spin():
    os.nice(0)
    x = 0
    while True:
        x = (x * 1103515245 + 12345) & 0xFFFFFFFF


def cpu(n):
    ps = [mp.Process(target=_spin, daemon=True) for _ in range(n)]
    [p.start() for p in ps]; [p.join() for p in ps]


def gpu(model):
    import cupy as cp
    from edgert import Engine
    eng = Engine(f"models/{model}.engine"); ctx = eng.engine.create_execution_context()
    ctx.set_input_shape(eng.inp, eng.in_shape)
    a, b = cp.zeros(eng.in_shape, cp.float32), cp.zeros(eng.out_shape, cp.float32)
    ctx.set_tensor_address(eng.inp, a.data.ptr); ctx.set_tensor_address(eng.out, b.data.ptr)
    s = cp.cuda.Stream(non_blocking=True)
    while True:
        ctx.execute_async_v3(s.ptr); s.synchronize()


def mem(gb):
    import numpy as np
    blocks = []
    for _ in range(int(gb * 4)):
        blk = np.ones(256 * 1024 * 1024 // 8, np.float64); blocks.append(blk)
    while True:
        for blk in blocks: blk[::512] += 1
        time.sleep(1)


if __name__ == "__main__":
    kind, arg = sys.argv[1], sys.argv[2]
    {"cpu": lambda: cpu(int(arg)), "gpu": lambda: gpu(arg), "mem": lambda: mem(float(arg))}[kind]()
