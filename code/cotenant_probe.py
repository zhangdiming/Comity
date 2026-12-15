import os, struct, sys, time
import cotenant


def main(model, hz, cpu=None):
    if cpu is not None: os.sched_setaffinity(0, {cpu})
    import cupy as cp
    ctx, run = cotenant._bind(model); s = run.keep[2]
    ev0, evs, eve = cp.cuda.Event(), cp.cuda.Event(), cp.cuda.Event()

    def job():
        evs.record(s)
        if not ctx.execute_async_v3(s.ptr): raise RuntimeError(f"{model}: execute_async_v3 failed")
        t = time.perf_counter(); eve.record(s); s.synchronize()
        return t

    for _ in range(20): job()
    ev0.record(s); s.synchronize()
    fd = os.open(f"{cotenant.SHM}/eatp_{os.getpid()}", os.O_CREAT | os.O_WRONLY | os.O_APPEND | os.O_TRUNC, 0o644)
    period = 1.0 / hz; t_rel = time.perf_counter(); nan = float("nan")
    while True:
        now = time.perf_counter()
        if now < t_rel: time.sleep(t_rel - now)
        t_wake = time.perf_counter(); t_enq = job(); t_done = time.perf_counter()
        os.write(fd, struct.pack("<7d", t_rel, t_wake, t_enq, cp.cuda.get_elapsed_time(ev0, evs),
                                 cp.cuda.get_elapsed_time(ev0, eve), t_done, 0.0))
        t_rel += period
        while time.perf_counter() - t_rel > period:
            os.write(fd, struct.pack("<7d", t_rel, nan, nan, nan, nan, nan, 1.0)); t_rel += period


def read(t0, t1):

    import numpy as np
    dt = [(k, "<f8") for k in ("t_rel", "t_wake", "t_enq", "g_s", "g_e", "t_done", "skip")]; out = []
    for f in os.listdir(cotenant.SHM):
        if f.startswith("eatp_"):
            with open(f"{cotenant.SHM}/{f}", "rb") as fh: b = fh.read()
            x = np.frombuffer(b[:len(b) // 56 * 56], dtype=dt)
            out.append(x[(x["t_rel"] >= t0) & (x["t_rel"] < t1)])
    return np.concatenate(out) if out else np.zeros(0, dt)


def clear():
    for f in os.listdir(cotenant.SHM):
        if f.startswith("eatp_"):
            try: os.unlink(f"{cotenant.SHM}/{f}")
            except OSError: pass


if __name__ == "__main__":
    m, hz = sys.argv[1].split(":")
    main(m, float(hz), int(sys.argv[2]) if len(sys.argv) > 2 else None)
