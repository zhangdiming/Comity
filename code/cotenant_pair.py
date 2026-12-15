import math, struct, sys, time
import cotenant, yieldrt
from cotenant_y import job_estimate


def partner_t0(pid, timeout=30.0):
    path = f"{yieldrt.SHM}/{yieldrt.HINT}{pid}"; t_end = time.perf_counter() + timeout
    while time.perf_counter() < t_end:
        try:
            with open(path, "rb") as fh: return struct.unpack("<3d", fh.read(24))[0]
        except (OSError, struct.error):
            time.sleep(0.01)
    raise RuntimeError(f"no record of partner {pid}")


def gpulat_pair(model, hz, lead, partner, offset):
    ctx, run = cotenant._bind(model)
    warm = []
    for _ in range(20):
        t = time.perf_counter(); run(); warm.append(time.perf_counter() - t)
    log = cotenant.LatLog("gpu"); period = 1.0 / hz
    base = partner_t0(partner) + offset * period; earliest = time.perf_counter() + max(period, lead)
    t_rel = base + math.ceil((earliest - base) / period) * period
    yieldrt.write_hint(t_rel, period, job_estimate(warm)); flag = yieldrt.BusyFlag()
    while True:
        now = time.perf_counter()
        if now < t_rel: time.sleep(t_rel - now)
        flag.begin(time.perf_counter()); run(); flag.end(); log.add(t_rel, time.perf_counter() - t_rel); t_rel += period
        while time.perf_counter() - t_rel > period:
            log.add(t_rel, float("nan")); t_rel += period


if __name__ == "__main__":
    model, hz = sys.argv[2].split(":")
    gpulat_pair(model, float(hz), float(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]))
