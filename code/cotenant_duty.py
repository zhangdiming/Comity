import sys, time
import cotenant


def duty(model, period, d):
    ctx, run = cotenant._bind(model); c = cotenant.Counter("gpu"); t0 = time.perf_counter()
    while True:
        x = (time.perf_counter() - t0) % period
        if x < d * period:
            run(); c.add()
        else:
            c.flush(force=True); time.sleep(period - x)


if __name__ == "__main__":
    m, p, d = sys.argv[1].split(":")
    duty(m, float(p), float(d))
