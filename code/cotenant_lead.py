import sys, time
import cotenant, yieldrt
from cotenant_y import job_estimate


def gpulat_lead(model, hz, lead):
    ctx, run = cotenant._bind(model)
    warm = []
    for _ in range(20):
        t = time.perf_counter(); run(); warm.append(time.perf_counter() - t)
    log = cotenant.LatLog("gpu"); period = 1.0 / hz; t_rel = time.perf_counter() + max(period, lead)
    yieldrt.write_hint(t_rel, period, job_estimate(warm)); flag = yieldrt.BusyFlag()
    while True:
        now = time.perf_counter()
        if now < t_rel: time.sleep(t_rel - now)
        flag.begin(time.perf_counter()); run(); flag.end(); log.add(t_rel, time.perf_counter() - t_rel); t_rel += period
        while time.perf_counter() - t_rel > period:
            log.add(t_rel, float("nan")); t_rel += period


if __name__ == "__main__":
    model, hz = sys.argv[2].split(":")
    gpulat_lead(model, float(hz), float(sys.argv[3]))
