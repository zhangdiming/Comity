import argparse, json, os, signal, subprocess, sys, time

MODEL, NEIGHBOUR, LOAD = "yolo11n", ("lat_h1", "yolo11n_seg_fp16:30"), 0.6
ARMS, TARGETS = ("mps", "separate"), ("service", "third", "control")
ALONE_S, PRE_S, POST_S = 5.0, 10.0, 10.0
SHM = "/dev/shm"
BAD = r'''extern "C" __global__ void bad(unsigned long long a) { *((volatile int*)a) = 1; }'''
BAD_ADDR = 0xdead0000


def pc():
    return time.perf_counter()


def nb_read(t0, t1):

    import numpy as np
    dt = [(k, "<f8") for k in ("t_rel", "t_wake", "t_enq", "g_s", "g_e", "t_done", "skip")]; out = []
    for f in os.listdir(SHM):
        if f.startswith("eatp_"):
            with open(f"{SHM}/{f}", "rb") as fh: b = fh.read()
            x = np.frombuffer(b[:len(b) // 56 * 56], dtype=dt)
            out.append(x[(x["t_rel"] >= t0) & (x["t_rel"] < t1)])
    return np.concatenate(out) if out else np.zeros(0, dt)


def nb_stats(x, period, span):
    import numpy as np
    ok = x[x["skip"] == 0]; lat = (ok["t_done"] - ok["t_rel"]) * 1e3
    return dict(n=int(len(ok)), n_expected=int(round(span / period)), skipped=int((x["skip"] == 1).sum()),
                p99=round(float(np.percentile(lat, 99)), 2) if len(lat) else None,
                dl_miss=round(float((lat > period * 1e3).mean()), 4) if len(lat) else None,
                last_release=round(float(ok["t_rel"].max()), 3) if len(ok) else None)


def clear_shm():
    for f in os.listdir(SHM):
        if f.startswith(("eatp_", "eahint_", "eabusy_")):
            try: os.unlink(f"{SHM}/{f}")
            except OSError: pass


def wait_file(path, timeout):
    t = pc()
    while pc() - t < timeout:
        if os.path.exists(path):
            time.sleep(0.05)
            with open(path) as fh: return json.load(fh)
        time.sleep(0.05)
    return None


def put(path, obj):
    with open(path + ".tmp", "w") as fh: json.dump(obj, fh)
    os.replace(path + ".tmp", path)


def tail(path, n=4):
    try:
        with open(path, errors="replace") as fh: return [l.rstrip() for l in fh.readlines()[-n:]]
    except OSError: return []


def kill(p):
    if p is not None and p.poll() is None:
        try: os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError: pass
    if p is not None:
        try: p.wait(timeout=10)
        except subprocess.TimeoutExpired: pass


def mps_pids():

    out = subprocess.run(["pgrep", "-u", str(os.getuid()), "-x", "nvidia-cuda-mps"], capture_output=True, text=True).stdout.split()
    return sorted(int(x) for x in out)


def mps_stop(env):
    try: subprocess.run(["nvidia-cuda-mps-control"], input="quit\n", text=True, env=env, timeout=15)
    except subprocess.TimeoutExpired: pass
    time.sleep(2.0); left = mps_pids()
    for pid in left:
        try: os.kill(pid, signal.SIGKILL)
        except ProcessLookupError: pass
    return left


def driver(a):
    import numpy as np
    out = "results/mpsfault_smoke.jsonl" if a.smoke else "results/mpsfault_demo.jsonl"
    alone_s, pre_s, post_s = (2.0, 3.0, 4.0) if a.smoke else (ALONE_S, PRE_S, POST_S)
    period = 1.0 / float(NEIGHBOUR[1].split(":")[1]); base = os.path.abspath("results/mpsfault_runs")
    if mps_pids(): raise SystemExit("an MPS process of this user is running before the start")
    combos = [(arm, tg) for arm in ARMS for tg in TARGETS]
    for rep in range(a.reps):
        order = combos[rep % len(combos):] + combos[:rep % len(combos)]
        for arm, target in order:
            run = f"{'smoke_' if a.smoke else ''}{arm}_{target}_r{rep}"; d = f"{base}/{run}"; os.makedirs(d, exist_ok=True)
            for f in ("pre.json", "fault.json", "fault_result.json", "post.json", "nb_trace.json"):
                if os.path.exists(f"{d}/{f}"): os.remove(f"{d}/{f}")
            env = dict(os.environ); mps = arm == "mps"
            if mps:
                env.update(CUDA_MPS_PIPE_DIRECTORY=f"{os.path.expanduser('~')}/edgeadart/mps/pipe", CUDA_MPS_LOG_DIRECTORY=f"{d}/mpslog")
                os.makedirs(env["CUDA_MPS_PIPE_DIRECTORY"], exist_ok=True); os.makedirs(env["CUDA_MPS_LOG_DIRECTORY"], exist_ok=True)
                subprocess.run(["nvidia-cuda-mps-control", "-d"], env=env, check=True); time.sleep(1.0)
            clear_shm(); nb = svc = fc = None; row = dict(run=run, arm=arm, target=target, rep=rep, model=MODEL,
                                                         neighbour=NEIGHBOUR[0], load=LOAD, smoke=a.smoke)
            try:
                nb = subprocess.Popen([sys.executable, "cotenant_hint.py", NEIGHBOUR[1]], stdout=subprocess.DEVNULL,
                                      stderr=open(f"{d}/neighbour.err", "w"), start_new_session=True,
                                      env=dict(env, CUDA_MPS_CLIENT_PRIORITY="0") if mps else env)
                time.sleep(8.0)
                if not any(f.startswith("eahint_") for f in os.listdir(SHM)): raise RuntimeError("neighbour wrote no hint")
                t = pc(); time.sleep(alone_s); row["nb_alone"] = nb_stats(nb_read(t, t + alone_s), period, alone_s)
                svc = subprocess.Popen([sys.executable, __file__, "--role", "service", "--arm", arm, "--target", target,
                                        "--run", d, "--pre", str(pre_s), "--post", str(post_s)],
                                       stdout=open(f"{d}/service.log", "w"), stderr=subprocess.STDOUT, start_new_session=True,
                                       env=dict(env, CUDA_MPS_CLIENT_PRIORITY="1") if mps else env)
                pre = wait_file(f"{d}/pre.json", 120)
                if pre is None: raise RuntimeError("service did not finish its pre-fault phase")
                row["svc_pre"] = {k: pre[k] for k in ("miss", "p99", "cfg", "yield")}
                row["nb_pre"] = nb_stats(nb_read(pre["t0"], pre["t1"]), period, pre["t1"] - pre["t0"])
                if target in ("third", "control"):
                    fc = subprocess.Popen([sys.executable, __file__, "--role", "fault", "--run", d] + (["--benign"] if target == "control" else []),
                                          stdout=open(f"{d}/fault.log", "w"), stderr=subprocess.STDOUT,
                                          start_new_session=True, env=dict(env, CUDA_MPS_CLIENT_PRIORITY="0") if mps else env)
                f = wait_file(f"{d}/fault.json", 60)
                if f is None: raise RuntimeError("no fault time")
                tf = f["t_fault"]; row["fault_error"] = (wait_file(f"{d}/fault_result.json", 15) or {}).get("error")
                while pc() < tf + post_s: time.sleep(0.1)
                row["nb_post"] = nb_stats(nb_read(tf + 1.0, tf + post_s - 1.0), period, post_s - 2.0)
                last = nb_read(tf - 1.0, tf + post_s); ok = last[last["skip"] == 0]
                row["nb_last_done_after_fault_s"] = round(float(ok["t_done"].max() - tf), 3) if len(ok) else None
                done = np.sort(ok["t_done"]); g = np.diff(done) if len(done) > 1 else np.zeros(0)
                after = done[1:] > tf if len(done) > 1 else np.zeros(0, bool)
                if after.any():
                    i = int(np.argmax(np.where(after, g, -1.0)))
                    row["nb_gap_max_s"] = round(float(g[i]), 3); row["nb_gap_start_s"] = round(float(done[i] - tf), 3)
                with open(f"{d}/nb_trace.json", "w") as fh:
                    json.dump([[round(float(r["t_rel"] - tf), 4), None if r["skip"] else round(float(r["t_done"] - tf), 4)]
                               for r in last], fh)
                row["nb_alive"] = nb.poll() is None; row["nb_rc"] = nb.poll(); row["nb_err"] = tail(f"{d}/neighbour.err")
                if target in ("third", "control"):
                    post = wait_file(f"{d}/post.json", 40)
                    row["svc_post"] = post; row["svc_post_ok"] = bool(post and post.get("done") and not post.get("error"))
                else:
                    row["svc_post"] = None; row["svc_post_ok"] = False
                row["svc_log"] = tail(f"{d}/service.log", 3); row["fault_log"] = tail(f"{d}/fault.log", 3) if fc else None
            except Exception as e:
                row["error"] = repr(e)
            finally:
                for p in (fc, svc, nb): kill(p)
                if mps: row["mps_left_killed"] = mps_stop(env)
                clear_shm(); time.sleep(3.0)
            with open(out, "a") as fh: fh.write(json.dumps(row) + "\n")
            print(run, {k: row.get(k) for k in ("nb_alone", "nb_pre", "nb_post", "nb_alive", "nb_gap_max_s", "svc_post_ok", "fault_error", "error")},
                  flush=True)


def service(a):
    import numpy as np, cupy as cp
    import controllers as C, yieldrt, yieldrt6
    from edgert import Engine, Config, spec_of
    from telemetry import Telemetry
    from run import load_images, SLO
    from charac import measure
    from scenario import charac, saturation
    from scenario_r4 import charac2, profile2, LOADS
    from yield_cells import YP, MARGIN, Policy
    from yield_cells6 import yield_config2
    bad = cp.RawKernel(BAD, "bad"); bad.kernel
    spec = spec_of(MODEL); eng = Engine(f"models/{MODEL}_fp16.engine"); imgs, _ = load_images(spec["task"])
    slo = SLO[spec["task"]]; rows1, _ = charac(MODEL); sat = saturation(rows1)
    rows2, alone_d, cells_d = charac2(MODEL); prof = profile2(rows2, sat); g = {p: prof[p]["g"] for p in prof}
    typed = C.ProfilePoliteTyped({k: v for k, v in cells_d.items() if k[0] in C.ProfilePoliteTyped.cond.values()}, sat, g, slo)
    pipe = yieldrt6.YieldPipeline6(eng, spec, Config("cpu", 1, 2), margin=MARGIN * slo, occ=g, sat=sat)
    tel = Telemetry().start(); rng = np.random.default_rng(7); rate = round(LOAD * sat, 1)
    Ld = min(LOADS, key=lambda x: abs(x - LOAD)); ctyped = typed.polite[("lat_gpu", Ld)]
    pol = None
    if a.arm == "separate":
        c2 = yield_config2(cells_d[("lat_gpu", Ld)], YP[spec["task"]])
        pipe.qmargin = True; pipe.shift = 0.0; pipe.mode = "auto"; pipe.set_config(c2); pipe.yield_on = True
        pipe.reset_limiter(); pol = Policy(pipe, c2, ctyped); pol.start(); cfg = c2
    else:
        pipe.set_config(ctyped); cfg = ctyped
    measure(pipe, imgs, rate, slo, 1.0, tel, rng); pipe.reset_stats()
    t0 = pc(); m = measure(pipe, imgs, rate, slo, a.pre, tel, rng); t1 = pc()
    put(f"{a.run}/pre.json", dict(t0=t0, t1=t1, miss=m.get("miss"), p99=m.get("p99"), cfg=cfg.key(), **{"yield": a.arm == "separate"}))
    if a.target == "service":
        tf = pc(); put(f"{a.run}/fault.json", dict(t_fault=tf, who="service"))
        try:
            bad((1,), (1,), (np.uint64(BAD_ADDR),)); cp.cuda.runtime.deviceSynchronize(); err = None
        except Exception as e:
            err = repr(e)
        put(f"{a.run}/fault_result.json", dict(error=err, t_error=pc())); print("fault:", err, flush=True)
        os._exit(0)
    res = {}

    def second():
        try:
            res["m"] = measure(pipe, imgs, rate, slo, a.post + 3.0, tel, rng)
        except Exception as e:
            res["err"] = repr(e)
    import threading
    th = threading.Thread(target=second, daemon=True); th.start(); th.join(a.post + 18.0)
    mm = res.get("m") or {}
    put(f"{a.run}/post.json", dict(done=not th.is_alive() and "m" in res, miss=mm.get("miss"), p99=mm.get("p99"),
                                   error=res.get("err")))
    os._exit(0)


def fault(a):

    import numpy as np, cupy as cp
    bad = cp.RawKernel(BAD, "bad"); bad.kernel; x = cp.zeros(16, cp.int32); cp.cuda.runtime.deviceSynchronize()
    tf = pc(); put(f"{a.run}/fault.json", dict(t_fault=tf, who="control" if a.benign else "third"))
    try:
        bad((1,), (1,), (np.uint64(x.data.ptr if a.benign else BAD_ADDR),)); cp.cuda.runtime.deviceSynchronize(); err = None
    except Exception as e:
        err = repr(e)
    put(f"{a.run}/fault_result.json", dict(error=err, t_error=pc())); print("fault:", err, flush=True)
    os._exit(0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", default="driver", choices=("driver", "service", "fault"))
    ap.add_argument("--arm", choices=ARMS); ap.add_argument("--target", choices=TARGETS); ap.add_argument("--run")
    ap.add_argument("--pre", type=float, default=PRE_S); ap.add_argument("--post", type=float, default=POST_S)
    ap.add_argument("--reps", type=int, default=3); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--benign", action="store_true")
    a = ap.parse_args()
    {"driver": driver, "service": service, "fault": fault}[a.role](a)
