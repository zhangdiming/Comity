import ctypes, os, struct, threading, time
from collections import deque
import yieldrt, yieldrt10

HERE = os.path.dirname(os.path.abspath(__file__))
_LIB = None


def _load_c_tracker():
    global _LIB
    if _LIB is not None:
        return _LIB
    so = os.path.join(HERE, "libbusytrack.so")
    if not os.path.exists(so):
        raise RuntimeError(f"Missing {so}; compile with: gcc -O2 -shared -fPIC -pthread busytrack.c -o libbusytrack.so -lm")
    lib = ctypes.CDLL(so)
    lib.bt_start.argtypes = [ctypes.c_int]
    lib.bt_start.restype = ctypes.c_void_p
    lib.bt_set_active.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.bt_set_active.restype = None
    lib.bt_sync_pids.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_int, ctypes.c_int,
    ]
    lib.bt_sync_pids.restype = None
    lib.bt_reset.argtypes = [ctypes.c_void_p]
    lib.bt_reset.restype = None
    lib.bt_snapshot.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_ulong), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.bt_snapshot.restype = ctypes.c_int
    lib.bt_stop.argtypes = [ctypes.c_void_p]
    lib.bt_stop.restype = None
    _LIB = lib
    return lib


class Hints11(yieldrt10.Hints10):


    def __init__(self, poll=0.25, pll_on=False, j_adapt=False, backend="c", active_gate=True):
        self.backend = backend
        self.active_gate = bool(active_gate)
        self._yield_active = not self.active_gate
        self._c_lib = None
        self._c_handle = None
        self._py_cpu_ms = 0.0
        self._c_cpu_ms = 0.0


        self.pll_on = pll_on
        self.j_adapt = j_adapt
        self._raw = {}
        self.phi = {}
        self._phi_hist = {}
        self.j_live = {}
        self._j_hist = {}
        self._active_s0 = {}
        self.pll_updates = 0
        self.pll_max_abs = 0.0
        self._plock = threading.Lock()

        if self.backend == "c":
            self._c_lib = _load_c_tracker()
            self._c_handle = self._c_lib.bt_start(500)
            self._c_lib.bt_set_active(self._c_handle, 1 if self._yield_active else 0)

        yieldrt.Hints.__init__(self, poll=poll)
        if self.backend != "c":
            threading.Thread(target=self._track_loop_py, daemon=True).start()

    def set_active(self, active):
        flag = True if not self.active_gate else bool(active)
        self._yield_active = flag
        if self._c_handle is not None:
            self._c_lib.bt_set_active(self._c_handle, 1 if flag else 0)

    def reset_pll(self):
        super().reset_pll()
        if self._c_handle is not None:
            self._c_lib.bt_reset(self._c_handle)

    def _pull_c_snapshot(self):
        if self._c_handle is None:
            return
        max_n = 16
        pids = (ctypes.c_int * max_n)()
        phis = (ctypes.c_double * max_n)()
        jls = (ctypes.c_double * max_n)()
        has_j = (ctypes.c_int * max_n)()
        upd = ctypes.c_ulong(0)
        mabs = ctypes.c_double(0.0)
        cpums = ctypes.c_double(0.0)
        n = self._c_lib.bt_snapshot(
            self._c_handle, max_n, pids, phis, jls, has_j,
            ctypes.byref(upd), ctypes.byref(mabs), ctypes.byref(cpums),
        )
        with self._plock:
            for i in range(n):
                pid = pids[i]
                self.phi[pid] = phis[i]
                if has_j[i]:
                    self.j_live[pid] = jls[i]
            self.pll_updates = int(upd.value)
            self.pll_max_abs = float(mabs.value)
            self._c_cpu_ms = float(cpums.value)

    def read(self):
        raw = {}
        for f in os.listdir(yieldrt.SHM):
            if not f.startswith(yieldrt.HINT) or f.endswith(".tmp"):
                continue
            try:
                pid = int(f[len(yieldrt.HINT):])
                if not os.path.exists(f"/proc/{pid}"):
                    continue
                with open(f"{yieldrt.SHM}/{f}", "rb") as fh:
                    t0, P, J = struct.unpack("<3d", fh.read(24))
                raw[pid] = (t0, P, J)
            except (OSError, ValueError, struct.error):
                pass
        if self._c_handle is not None:
            n = min(len(raw), 16)
            items = list(raw.items())[:n]
            pids = (ctypes.c_int * max(n, 1))(*[p for p, _ in items]) if n else (ctypes.c_int * 1)(0)
            t0s = (ctypes.c_double * max(n, 1))(*[v[0] for _, v in items]) if n else (ctypes.c_double * 1)(0.0)
            Ps = (ctypes.c_double * max(n, 1))(*[v[1] for _, v in items]) if n else (ctypes.c_double * 1)(0.0)
            Js = (ctypes.c_double * max(n, 1))(*[v[2] for _, v in items]) if n else (ctypes.c_double * 1)(0.0)
            self._c_lib.bt_sync_pids(self._c_handle, n, pids, t0s, Ps, Js, int(bool(self.pll_on)), int(bool(self.j_adapt)))
            self._pull_c_snapshot()
        with self._plock:
            for pid, (t0, P, J) in raw.items():
                old = self._raw.get(pid)
                if old is None or old[0] != t0 or old[1] != P:
                    if self._c_handle is None:
                        self.phi[pid] = 0.0
                        self._phi_hist[pid] = deque(maxlen=16)
                        self._j_hist.setdefault(pid, deque(maxlen=24))
                        self._active_s0.pop(pid, None)
            for pid in list(self._raw):
                if pid not in raw:
                    self.phi.pop(pid, None); self._phi_hist.pop(pid, None)
                    self.j_live.pop(pid, None); self._j_hist.pop(pid, None)
                    self._active_s0.pop(pid, None)
            self._raw = raw
            return self._effective_locked()

    def _track_loop_py(self):
        t0_cpu = time.thread_time()
        while not self._stop:
            active_ok = True if self.backend == "py_ungated" else self._yield_active
            if active_ok and (self.pll_on or self.j_adapt) and self._raw:
                self._step_track()
                self._py_cpu_ms = (time.thread_time() - t0_cpu) * 1e3
                time.sleep(5e-4)
            else:
                self._py_cpu_ms = (time.thread_time() - t0_cpu) * 1e3
                time.sleep(0.02)
        self._py_cpu_ms = (time.thread_time() - t0_cpu) * 1e3

    def tracker_cpu_ms(self):
        if self.backend == "c":
            if self._c_handle is not None:
                self._pull_c_snapshot()
            return round(self._c_cpu_ms, 2)
        return round(self._py_cpu_ms, 2)

    def stop(self):
        super().stop()
        if self._c_handle is not None:
            self._pull_c_snapshot()
            self._c_lib.bt_stop(self._c_handle)
            self._c_handle = None


class YieldPipeline11(yieldrt10.YieldPipeline10):


    def __init__(self, eng, spec, cfg, fix_c=True, g_quantile=0.50, pll_on=False, j_adapt=False,
                 hints=None, tracker_backend="c", active_gate=True, **kw):
        self._sub_cpu_ms = 0.0
        if hints is None:
            hints = Hints11(pll_on=pll_on, j_adapt=j_adapt, backend=tracker_backend, active_gate=active_gate)
        super().__init__(eng, spec, cfg, fix_c=fix_c, g_quantile=g_quantile,
                         pll_on=pll_on, j_adapt=j_adapt, hints=hints, **kw)

    def advise(self, placement):
        m = super().advise(placement)
        if hasattr(self.hints, "set_active"):


            lam = self.rate()
            lim = self.headroom * (self.band if self.yield_on else 1.0) * (self.sat or 1e9)
            self.hints.set_active(bool(self.hints.items) and (self.yield_on or lam <= lim))
        return m

    def set_config(self, cfg):
        ok = super().set_config(cfg)
        if ok and hasattr(self.hints, "set_active"):
            if self.yield_on:
                self.hints.set_active(True)
            elif not self.hints.items:
                self.hints.set_active(False)
        return ok

    def _submitter(self):
        t0_cpu = time.thread_time()
        try:
            super()._submitter()
        finally:
            self._sub_cpu_ms = (time.thread_time() - t0_cpu) * 1e3

    def overhead_stats(self):
        return dict(
            tracker_cpu_ms=self.hints.tracker_cpu_ms() if hasattr(self.hints, "tracker_cpu_ms") else None,
            submitter_cpu_ms=round(self._sub_cpu_ms, 2),
        )
