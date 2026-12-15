import os, threading, time

HW = "/sys/devices/platform/bus@0/c240000.i2c/i2c-1/1-0040/hwmon/hwmon4/"
GPU = "/sys/devices/platform/bus@0/17000000.gpu/"
TCK = os.sysconf("SC_CLK_TCK"); NCPU = os.cpu_count()


def _read(p, cast=int):
    try:
        with open(p) as f: return cast(f.read().split()[0])
    except Exception:
        return None


def _thermal(name):
    for z in os.listdir("/sys/class/thermal"):
        if z.startswith("thermal_zone") and _read(f"/sys/class/thermal/{z}/type", str) == name:
            return f"/sys/class/thermal/{z}/temp"


def _cdevs():

    out = {}
    for d in os.listdir("/sys/class/thermal"):
        if d.startswith("cooling_device"):
            t = _read(f"/sys/class/thermal/{d}/type", str)
            if t and ("throttle" in t or t.startswith("cpufreq") or t.startswith("devfreq")):
                out[t] = f"/sys/class/thermal/{d}/cur_state"
    return out


def _hwmon(name):
    for h in os.listdir("/sys/class/hwmon"):
        if _read(f"/sys/class/hwmon/{h}/name", str) == name: return f"/sys/class/hwmon/{h}/"


HW = _hwmon("ina3221") or HW


def _cpu_total():
    with open("/proc/stat") as f: v = list(map(int, f.readline().split()[1:]))
    idle = v[3] + v[4]; return sum(v) - idle, sum(v)


def _proc_cpu(pid="self"):
    with open(f"/proc/{pid}/stat") as f: v = f.read().rsplit(")", 1)[1].split()
    return int(v[11]) + int(v[12])


class Telemetry:
    def __init__(self, period=0.1):
        self.period = period; self.samples = []; self.latest = {}; self._stop = False
        self.tj = _thermal("tj-thermal")
        self.zones = {k: _thermal(f"{k}-thermal") for k in ("cpu", "gpu", "soc0", "soc1", "soc2")}
        self.cdev = _cdevs(); self.fan = _hwmon("pwmfan"); self.tach = _hwmon("pwm_tach"); self.oc = _hwmon("soctherm_oc")
        self.th = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self.th.start(); return self

    def stop(self):
        self._stop = True; self.th.join()

    def _loop(self):
        from cotenant import read_counters
        b0, t0 = _cpu_total(); p0 = _proc_cpu(); w0 = time.perf_counter(); c0 = read_counters(); x0 = _ctxsw()
        while not self._stop:
            time.sleep(self.period)
            b1, t1 = _cpu_total(); p1 = _proc_cpu(); w1 = time.perf_counter()
            total_cores = NCPU * (b1 - b0) / max(t1 - t0, 1)
            own_cores = (p1 - p0) / TCK / (w1 - w0)
            v, i = _read(HW + "in1_input"), _read(HW + "curr1_input")
            rail = lambda n: (_read(HW + f"in{n}_input") or 0) * (_read(HW + f"curr{n}_input") or 0) / 1e6
            c1 = read_counters(); x1 = _ctxsw(); dt = max(w1 - w0, 1e-6)
            mi = _meminfo_all(); z = {k: (_read(p) or 0) / 1000.0 if p else None for k, p in self.zones.items()}
            cd = {k: _read(p) or 0 for k, p in self.cdev.items()}
            s = dict(t=w1, cpu_total=total_cores, cpu_own=own_cores, cpu_other=max(total_cores - own_cores, 0.0),
                     gpu_load=(_read(GPU + "load") or 0) / 1000.0,
                     mem_avail_mb=_meminfo("MemAvailable") / 1024, rss_mb=_status("VmRSS") / 1024,
                     temp_c=(_read(self.tj) or 0) / 1000.0 if self.tj else None,
                     cpu_mhz=(_read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq") or 0) / 1000,
                     gpu_mhz=(_read(GPU + "devfreq/17000000.gpu/cur_freq") or 0) / 1e6,
                     power_w=(v * i / 1e6) if v and i else None,
                     p_cpu_gpu_cv_w=rail(2), p_soc_w=rail(3),
                     temp_cpu=z["cpu"], temp_gpu=z["gpu"], temp_soc=max(z[k] or 0 for k in ("soc0", "soc1", "soc2")),
                     cpu4_mhz=(_read("/sys/devices/system/cpu/cpu4/cpufreq/scaling_cur_freq") or 0) / 1000,
                     mem_used_mb=(mi["MemTotal"] - mi["MemAvailable"]) / 1024, cached_mb=mi.get("Cached", 0) / 1024,
                     fan_pwm=_read(self.fan + "pwm1") if self.fan else None,
                     fan_rpm=_read(self.tach + "rpm") if self.tach else None,
                     throttle=sum(v for k, v in cd.items() if "throttle" in k),
                     clk_cap=sum(v for k, v in cd.items() if "throttle" not in k),

                     ct_cpu_rate=max(c1.get("cpu", 0) - c0.get("cpu", 0), 0) / dt if "cpu" in c1 else None,
                     ct_gpu_rate=max(c1.get("gpu", 0) - c0.get("gpu", 0), 0) / dt if "gpu" in c1 else None,
                     nvcsw_s=(x1[1] - x0[1]) / dt, vcsw_s=(x1[0] - x0[0]) / dt,
                     oc_events=sum(_read(self.oc + f"oc{n}_event_cnt") or 0 for n in (1, 2, 3)) if self.oc else None)
            self.samples.append(s); self.latest = s
            b0, t0, p0, w0, c0, x0 = b1, t1, p1, w1, c1, x1

    def window(self, seconds):

        now = time.perf_counter(); xs = [s for s in self.samples[-int(seconds / self.period) - 2:] if now - s["t"] <= seconds]
        if not xs: return dict(self.latest)
        out = {}
        for k in xs[0]:
            v = [s[k] for s in xs if s.get(k) is not None]
            out[k] = sum(v) / len(v) if v else None
        return out


def _meminfo(key):
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith(key): return int(line.split()[1])


def _meminfo_all():
    out = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1); out[k] = int(v.split()[0])
    return out


def _ctxsw():
    v = n = 0
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("voluntary_ctxt_switches"): v = int(line.split()[1])
            elif line.startswith("nonvoluntary_ctxt_switches"): n = int(line.split()[1])
    return v, n


def _status(key):
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(key): return int(line.split()[1])
    return 0
