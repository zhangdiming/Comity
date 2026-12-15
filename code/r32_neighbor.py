from pathlib import Path
import os, subprocess, sys, time

SPECS = {'lat_t1':'yolo11s_fp16:60', 'lat_t4':'yolo11n_seg_fp16:50'}
if __name__ == '__main__':
    os.umask(0o022)
    ctrl = Path('request')
    p = current = None
    def end():
        if p is None:
            return
        if p.poll() is None:
            p.terminate()
        p.wait(timeout=10)
        for tag in ('eahint_', 'eabusy_', 'eatl_gpu_'):
            Path('/dev/shm',tag+str(p.pid)).unlink(missing_ok=True)
    try:
        until = time.monotonic()+1800
        while time.monotonic() < until:
            if p is not None and p.poll() is not None:
                raise RuntimeError(f'neighbour exited {p.returncode}')
            key = ctrl.read_text().strip() if ctrl.exists() else None
            if key == 'done':
                break
            if key in SPECS and key != current:
                end()
                current = key
                p = subprocess.Popen([sys.executable,'-B','cotenant_lead.py','gpulat',SPECS[key],'0.5'])
                print('neighbour', time.time(), key, p.pid, os.getuid(), flush=True)
            time.sleep(.2)
    finally:
        end()
