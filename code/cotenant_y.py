import sys, time
import numpy as np
import cotenant, yieldrt


def job_estimate(warm):
    return float(np.median(sorted(warm[10:])[:3]))


def gpulat_announced(model, hz):
    ctx, run = cotenant._bind(model)
    warm = []
    for _ in range(20):
        t = time.perf_counter(); run(); warm.append(time.perf_counter() - t)
    log = cotenant.LatLog("gpu"); period = 1.0 / hz; t_rel = time.perf_counter() + period
    yieldrt.write_hint(t_rel, period, job_estimate(warm)); flag = yieldrt.BusyFlag()
    while True:
        now = time.perf_counter()
        if now < t_rel: time.sleep(t_rel - now)
        flag.begin(time.perf_counter()); run(); flag.end(); log.add(t_rel, time.perf_counter() - t_rel); t_rel += period
        while time.perf_counter() - t_rel > period:
            log.add(t_rel, float("nan")); t_rel += period


if __name__ == "__main__":
    kind, arg = sys.argv[1], sys.argv[2]
    if kind == "gpulat":
        gpulat_announced(arg.split(":")[0], float(arg.split(":")[1]))
    else:
        sys.argv = ["cotenant.py", kind, arg]
        {"cpu": lambda: cotenant.cpu(int(arg)), "gpu": lambda: cotenant.gpu(arg), "mem": lambda: cotenant.mem(float(arg)),
         "cpulat": lambda: cotenant.cpulat(*map(float, arg.split(":")))}[kind]()
