import os, struct, sys, time
import numpy as np
import cotenant, yieldrt


def main(model, hz, hint=True):
    import cupy as cp
    ctx, run = cotenant._bind(model); s = run.keep[2]
    ev0, evs, eve = cp.cuda.Event(), cp.cuda.Event(), cp.cuda.Event()

    def job():
        evs.record(s)
        if not ctx.execute_async_v3(s.ptr): raise RuntimeError(f"{model}: execute_async_v3 failed")
        t = time.perf_counter(); eve.record(s); s.synchronize()
        return t

    warm = []
    for _ in range(20):
        t = time.perf_counter(); job(); warm.append(time.perf_counter() - t)
    ev0.record(s); s.synchronize()
    fd = os.open(f"{cotenant.SHM}/eatp_{os.getpid()}", os.O_CREAT | os.O_WRONLY | os.O_APPEND | os.O_TRUNC, 0o644)
    period = 1.0 / hz; t_rel = time.perf_counter() + period; nan = float("nan")
    if hint: yieldrt.write_hint(t_rel, period, float(np.median(warm[10:]))); flag = yieldrt.BusyFlag()
    while True:
        now = time.perf_counter()
        if now < t_rel: time.sleep(t_rel - now)
        t_wake = time.perf_counter()
        if hint: flag.begin(t_wake)
        t_enq = job(); t_done = time.perf_counter()
        if hint: flag.end()
        os.write(fd, struct.pack("<7d", t_rel, t_wake, t_enq, cp.cuda.get_elapsed_time(ev0, evs),
                                 cp.cuda.get_elapsed_time(ev0, eve), t_done, 0.0))
        t_rel += period
        while time.perf_counter() - t_rel > period:
            os.write(fd, struct.pack("<7d", t_rel, nan, nan, nan, nan, nan, 1.0)); t_rel += period


if __name__ == "__main__":
    m, hz = sys.argv[1].split(":")
    main(m, float(hz), "--no-hint" not in sys.argv[2:])
