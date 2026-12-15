import argparse, json, os, signal, subprocess, sys, time
import numpy as np
import controllers as C
import cotenant_probe, yieldrt, yieldrt9
from edgert import Engine, Config, spec_of
from telemetry import Telemetry
from run import load_images, SLO
from charac import measure
from charac2 import FIELDS
from scenario import charac, saturation
from scenario_r4 import charac2, profile2, LOADS
from yield_probe import ct_stats
from yield_cells import YP, MARGIN, Policy
from yield_cells6 import yield_config2
from yield_cells9 import NEIGH, MODELS9, dl_stats

CT, LOAD, JOIN = "lat_h4", 0.35, 20.0
CTL, STAT = "/dev/shm/comity_xctl", "/dev/shm/comity_xstat"
ARMS = ("typed", "nowait", "yield3")


class Remote:

    seq = int(time.time())

    def send(self, **c):
        Remote.seq += 1; c["seq"] = Remote.seq; tmp = CTL + ".tmp"
        with open(tmp, "w") as fh: json.dump(c, fh)
        os.chmod(tmp, 0o644); os.replace(tmp, CTL)
        t = time.perf_counter()
        while time.perf_counter() - t < 10.0:
            try:
                with open(STAT) as fh: s = json.load(fh)
                if s.get("seq") == Remote.seq: return s
            except (OSError, ValueError):
                pass
            time.sleep(0.05)
        raise RuntimeError(f"supervisor did not answer {c}")

    def start(self, spec, mps_pipe=None): return self.send(cmd="start", spec=spec, mps_pipe=mps_pipe)

    def stop(self): return self.send(cmd="stop")


def hint_of(pid):
    return os.path.exists(f"/dev/shm/{yieldrt.HINT}{pid}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--dur", type=float, default=10.0)
    ap.add_argument("--reps", type=int, default=3); ap.add_argument("--mps", choices=("low",), default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.mps and (not os.environ.get("CUDA_MPS_PIPE_DIRECTORY") or os.environ.get("CUDA_MPS_CLIENT_PRIORITY") != "1"):
        raise SystemExit("--mps low: CUDA_MPS_PIPE_DIRECTORY and CUDA_MPS_CLIENT_PRIORITY=1 must be set")
    spec = spec_of(a.model); eng = Engine(f"models/{a.model}_fp16.engine"); imgs, _ = load_images(spec["task"])
    slo = SLO[spec["task"]]; rows1, _ = charac(a.model); sat = saturation(rows1)
    rows2, alone_d, cells_d = charac2(a.model); prof = profile2(rows2, sat); g = {p: prof[p]["g"] for p in prof}
    typed = C.ProfilePoliteTyped({k: v for k, v in cells_d.items() if k[0] in C.ProfilePoliteTyped.cond.values()}, sat, g, slo)
    pipe = yieldrt9.YieldPipeline9(eng, spec, Config("cpu", 1, 2), slo=slo, margin=MARGIN * slo, occ=g, sat=sat)
    tel = Telemetry().start(); rng = np.random.default_rng(MODELS9.index(a.model) + 500 + (100 if a.mps else 0))
    spec_ct = NEIGH[CT]["spec"]; dls = {"1.5": NEIGH[CT]["d15_ms"], "2": NEIGH[CT]["d20_ms"]}
    period = 1.0 / float(spec_ct.split(":")[1]); rate = round(LOAD * sat, 1); Ld = min(LOADS, key=lambda v: abs(v - LOAD))
    cfg = {"typed": typed.polite[("lat_gpu", Ld)], "yield3": yield_config2(cells_d[("lat_gpu", Ld)], YP[spec["task"]])}
    cfg["nowait"] = cfg["yield3"]; cfg["mps-low"] = cfg["mps-low-x"] = cfg["typed"]
    rem = Remote(); ct_env = dict(os.environ, CUDA_MPS_CLIENT_PRIORITY="0") if a.mps else None
    blocks = (("same", ("mps-low",)), ("join", ()), ("other", ("mps-low-x",))) if a.mps else (("same", ARMS), ("other", ARMS))
    with open(a.out or f"results/r24c3_xuser_{a.model}.jsonl", "a") as f:
        def emit(row):
            f.write(json.dumps(row) + "\n"); f.flush()
            print(row["owner"], row["arm"], row.get("cfg"), "miss %s | ct p99 %s dmiss %s" % (
                None if row.get("miss") is None else round(row["miss"], 4), None if row.get("ct_p99") is None else round(row["ct_p99"], 2),
                row.get("ct_dmiss1.5")), flush=True)
        base = dict(model=a.model, cotenant=CT, mps=a.mps)
        for owner, arms in blocks:
            cotenant_probe.clear(); yieldrt.clear_hints(); p = None
            try:
                if owner == "same":
                    p = subprocess.Popen([sys.executable, "cotenant_hint.py", spec_ct], stdout=subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL, start_new_session=True, env=ct_env)
                    pid = p.pid
                else:
                    s = rem.start(spec_ct, os.environ["CUDA_MPS_PIPE_DIRECTORY"] if owner == "join" else None); pid = s["pid"]
                if owner == "join":
                    t = time.perf_counter()
                    while time.perf_counter() - t < JOIN and not hint_of(pid): time.sleep(0.1)
                    ok = hint_of(pid); waited = time.perf_counter() - t
                    with open(STAT) as fh: st = json.load(fh)
                    tail = open(st["log"]).read()[-1500:] if st.get("log") and os.path.exists(st["log"]) else None
                    emit(dict(base, owner="other", load=None, arm="mps-join", announced=ok, waited_s=waited, state=st, log_tail=tail))
                    continue
                time.sleep(8.0)
                if not pipe.hints.read(): raise RuntimeError(f"{owner}: no hint")
                t0 = time.perf_counter(); time.sleep(a.dur); x = cotenant_probe.read(t0, t0 + a.dur)
                if len(x) < 0.8 * a.dur / period: raise RuntimeError(f"{owner}: neighbour logged {len(x)} releases alone")
                emit(dict(base, owner=owner, load=None, arm="alone-mps" if a.mps else "alone", cfg="alone",
                          **ct_stats(x, period), **dl_stats(x, dls), **{q: tel.window(a.dur).get(q) for q in FIELDS}))
                for rep in range(a.reps):
                    k = rep % len(arms); order = arms[k:] + arms[:k]
                    for pos, arm in enumerate(order):
                        yl = arm in ("nowait", "yield3")
                        pipe.qmargin = yl; pipe.mode = "auto"; pipe.shift = 0.0
                        pipe.nowait = arm == "nowait"; pipe.budget_on = arm == "yield3"; pipe.reset_budget()
                        pipe.set_config(cfg[arm]); pipe.yield_on = yl
                        pol = None
                        if yl: pol = Policy(pipe, cfg[arm], cfg["typed"]); pol.start()
                        measure(pipe, imgs, rate, slo, 1.0, tel, rng); pipe.reset_stats()
                        if pol: pol.n = pol.ny = 0
                        t0 = time.perf_counter(); m = measure(pipe, imgs, rate, slo, a.dur, tel, rng); t1 = time.perf_counter()
                        if pol: pol.done = True; pol.join(); m["yield_share"] = pol.share()
                        w = tel.window(a.dur); m.update({q: w.get(q) for q in FIELDS}); x = cotenant_probe.read(t0, t0 + a.dur)
                        if len(x) < 0.8 * a.dur / period: raise RuntimeError(f"{owner} {arm}: {len(x)} releases")
                        emit(dict(base, owner=owner, load=LOAD, rate=rate, rep=rep, pos=pos, arm=arm, cfg=cfg[arm].key(), **m,
                                  **ct_stats(x, period), **dl_stats(x, dls), **pipe.stats, **pipe.budget_stats(t0, t1)))
                        pipe.yield_on = False; pipe.nowait = False; pipe.budget_on = False; pipe.reset_budget()
            finally:
                if p is not None: os.killpg(p.pid, signal.SIGKILL); p.wait()
                if owner != "same": rem.stop()
                time.sleep(2.0)
    tel.stop(); pipe.stop(); cotenant_probe.clear(); yieldrt.clear_hints()
