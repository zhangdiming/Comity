import sys, time
import cotenant


def gpu_logged(model):
    ctx, run = cotenant._bind(model); c = cotenant.Counter("gpu"); log = cotenant.LatLog("gpube")
    while True:
        t0 = time.perf_counter(); run(); t1 = time.perf_counter()
        c.add(); log.add(t0, t1 - t0)


if __name__ == "__main__":
    kind, arg = sys.argv[1], sys.argv[2]
    if kind != "gpu": raise SystemExit("betenant_log.py runs only the best-effort GPU co-tenant (kind gpu)")
    gpu_logged(arg)
