import json, os, signal, subprocess, sys, time

SHM = "/dev/shm"; CTL = f"{SHM}/comity_xctl"; STAT = f"{SHM}/comity_xstat"
HERE = os.path.dirname(os.path.abspath(__file__))
LIB = f"{HERE}/env/lib/python3.11/site-packages/nvidia/cu13/lib"


def status(**d):
    tmp = f"{STAT}.tmp{os.getpid()}"
    with open(tmp, "w") as fh: json.dump(d, fh)
    os.chmod(tmp, 0o644); os.replace(tmp, STAT)


def clean(pid):
    for pre in ("eatp_", "eahint_", "eabusy_"):
        try: os.unlink(f"{SHM}/{pre}{pid}")
        except OSError: pass


if __name__ == "__main__":
    os.umask(0o022); seq, p, log = None, None, None
    status(seq=None, state="stopped", pid=None, rc=None, log=None)
    while True:
        time.sleep(0.1)
        if p is not None and p.poll() is not None and seq is not None:
            status(seq=seq, state="exited", pid=p.pid, rc=p.returncode, log=log); clean(p.pid); p = None
        try:
            with open(CTL) as fh: c = json.load(fh)
        except (OSError, ValueError):
            continue
        if c.get("seq") == seq: continue
        seq = c["seq"]
        if p is not None:
            try: os.killpg(p.pid, signal.SIGKILL)
            except OSError: pass
            p.wait(); clean(p.pid); p = None
        if c["cmd"] == "quit":
            status(seq=seq, state="stopped", pid=None, rc=None, log=None); break
        if c["cmd"] == "stop":
            status(seq=seq, state="stopped", pid=None, rc=None, log=None); continue
        env = dict(os.environ, LD_LIBRARY_PATH=LIB + ":" + os.environ.get("LD_LIBRARY_PATH", ""), PYTHONNOUSERSITE="1")
        for k in ("CUDA_MPS_PIPE_DIRECTORY", "CUDA_MPS_CLIENT_PRIORITY"): env.pop(k, None)
        if c.get("mps_pipe"): env.update(CUDA_MPS_PIPE_DIRECTORY=c["mps_pipe"], CUDA_MPS_CLIENT_PRIORITY="0")
        log = f"{SHM}/comity_xlog_{seq}"
        fh = open(log, "w"); os.chmod(log, 0o644)
        p = subprocess.Popen([sys.executable, "cotenant_hint.py", c["spec"]], stdout=fh, stderr=subprocess.STDOUT,
                             start_new_session=True, env=env, cwd=HERE)
        fh.close(); status(seq=seq, state="running", pid=p.pid, rc=None, log=log)
