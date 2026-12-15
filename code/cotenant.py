import os, struct, sys, time, multiprocessing as mp

SHM = "/dev/shm"


class Counter:
    def __init__(self, kind):
        self.path = f"{SHM}/eat_{kind}_{os.getpid()}"; self.n = 0; self.t = 0.0
        self.fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o644); self.flush(force=True)

    def add(self, k=1):
        self.n += k; self.flush()

    def flush(self, force=False):
        now = time.monotonic()
        if force or now - self.t >= 0.1:
            os.pwrite(self.fd, struct.pack("<q", self.n), 0); self.t = now


def _zlib_worker():
    import zlib, random
    rnd = random.Random(os.getpid()); text = bytes(rnd.choice(b"abcdefghij \n") for _ in range(256 * 1024))
    c = Counter("cpu")
    while True:
        zlib.compress(text, 6); c.add()


def cpu(n):
    ps = [mp.Process(target=_zlib_worker, daemon=True) for _ in range(n)]
    [p.start() for p in ps]; [p.join() for p in ps]


def _bind(model):

    import cupy as cp
    from edgert import Engine
    eng = Engine(f"models/{model}.engine"); ctx = eng.engine.create_execution_context()
    ctx.set_input_shape(eng.inp, eng.in_shape)
    bufs = [cp.zeros(eng.in_shape, cp.float32)] + [cp.zeros(sh, cp.float32) for sh in eng.out_shapes]
    ctx.set_tensor_address(eng.inp, bufs[0].data.ptr)
    for n, b in zip(eng.outs, bufs[1:]): ctx.set_tensor_address(n, b.data.ptr)
    s = cp.cuda.Stream(non_blocking=True)

    def run():
        if not ctx.execute_async_v3(s.ptr): raise RuntimeError(f"{model}: execute_async_v3 failed")
        s.synchronize()
    run.keep = (eng, bufs, s)
    run(); return ctx, run


def gpu(model):
    ctx, run = _bind(model); c = Counter("gpu")
    while True:
        run(); c.add()


class LatLog:
    def __init__(self, kind):
        self.fd = os.open(f"{SHM}/eatl_{kind}_{os.getpid()}", os.O_CREAT | os.O_WRONLY | os.O_APPEND | os.O_TRUNC, 0o644)

    def add(self, t_rel, lat):
        os.write(self.fd, struct.pack("<dd", t_rel, lat))


def periodic(kind, hz, job):

    for _ in range(20): job()
    log = LatLog(kind); period = 1.0 / hz; t_rel = time.perf_counter()
    while True:
        now = time.perf_counter()
        if now < t_rel: time.sleep(t_rel - now)
        job(); log.add(t_rel, time.perf_counter() - t_rel); t_rel += period
        while time.perf_counter() - t_rel > period:
            log.add(t_rel, float("nan")); t_rel += period


def gpulat(model, hz):
    ctx, run = _bind(model)
    periodic("gpu", hz, run)


def cpulat(hz, kb):
    import zlib, random
    rnd = random.Random(os.getpid()); text = bytes(rnd.choice(b"abcdefghij \n") for _ in range(int(kb * 1024)))
    periodic("cpu", hz, lambda: zlib.compress(text, 6))


def read_lat(kind, t0, t1):

    import numpy as np
    out = []
    for f in os.listdir(SHM):
        if f.startswith(f"eatl_{kind}_"):
            with open(f"{SHM}/{f}", "rb") as fh: b = fh.read()
            x = np.frombuffer(b[:len(b) // 16 * 16], dtype=[("t", "<f8"), ("l", "<f8")])
            out.append(x["l"][(x["t"] >= t0) & (x["t"] < t1)])
    return np.concatenate(out) if out else np.zeros(0)


def mem(gb):
    import numpy as np
    blocks = [np.ones(256 * 1024 * 1024 // 8, np.float64) for _ in range(int(gb * 4))]
    while True:
        for blk in blocks: blk[::512] += 1
        time.sleep(1)


def read_counters():

    out = {}
    for f in os.listdir(SHM):
        if f.startswith("eat_"):
            kind = f.split("_")[1]
            try:
                with open(f"{SHM}/{f}", "rb") as fh: out[kind] = out.get(kind, 0) + struct.unpack("<q", fh.read(8))[0]
            except Exception:
                pass
    return out


def clear():
    for f in os.listdir(SHM):
        if f.startswith(("eat_", "eatl_")):
            try: os.unlink(f"{SHM}/{f}")
            except OSError: pass


if __name__ == "__main__":
    kind, arg = sys.argv[1], sys.argv[2]
    {"cpu": lambda: cpu(int(arg)), "gpu": lambda: gpu(arg), "mem": lambda: mem(float(arg)),
     "gpulat": lambda: gpulat(arg.split(":")[0], float(arg.split(":")[1])),
     "cpulat": lambda: cpulat(*map(float, arg.split(":")))}[kind]()
