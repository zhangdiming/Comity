import sys, time
import numpy as np
import cotenant, yieldrt
from cotenant_y import job_estimate


def gpulat_jitter(model, hz, lead, jit, seed):
    ctx, run = cotenant._bind(model)
    warm = []
    for _ in range(20):
        t = time.perf_counter(); run(); warm.append(time.perf_counter() - t)
    rng = np.random.default_rng(seed)
    log = cotenant.LatLog("gpu"); period = 1.0 / hz; t_grid = time.perf_counter() + max(period, lead)
    yieldrt.write_hint(t_grid, period, job_estimate(warm)); flag = yieldrt.BusyFlag()
    while True:
        t_rel = t_grid + rng.uniform(0.0, jit)
        now = time.perf_counter()
        if now < t_rel: time.sleep(t_rel - now)
        flag.begin(time.perf_counter()); run(); flag.end(); log.add(t_rel, time.perf_counter() - t_rel); t_grid += period
        while time.perf_counter() - t_grid > period:
            log.add(t_grid + rng.uniform(0.0, jit), float("nan")); t_grid += period


if __name__ == "__main__":
    model, hz = sys.argv[2].split(":")
    gpulat_jitter(model, float(hz), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]))
