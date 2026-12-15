import gzip, json, os, struct, subprocess, time
from types import SimpleNamespace
from pathlib import Path
from collections import Counter
import numpy as np
import scenario_r30 as base

STAGE = Path('/var/tmp/comity_xuser/r32')
OUT = Path('traces_r32_transfer')
from r32_select import MODELS, NEIGH, select
ARMS = ('fixed','reactive','full')
KEYS = NEIGH
SHM = Path('/dev/shm')
CAL = json.loads(Path('results/r30_calib.json').read_text())
GOV = Path('/sys/devices/platform/17000000.gpu/devfreq_dev/governor')

class External:

    def __init__(self,*args): pass
    def set(self,*args): pass
    def stop(self): pass

def send(key):
    tmp = STAGE/'request.tmp'
    tmp.write_text(key+'\n')
    os.replace(tmp,STAGE/'request')

def active(key):
    hints = list(SHM.glob('eahint_[0-9]*'))
    if len(hints) != 1 or hints[0].suffix:
        return
    pid = int(hints[0].name.split('_')[1])
    try:
        paths = [SHM/f'{tag}{pid}' for tag in ('eahint_', 'eabusy_', 'eatl_gpu_')]
        if len(list(SHM.glob('eatl_gpu_*'))) != 1 or len(list(SHM.glob('eabusy_*'))) != 1:
            return
        uid = Path(f'/proc/{pid}').stat().st_uid
        if uid == os.getuid() or any(p.stat().st_uid != uid for p in paths):
            return
        t0, period, job = struct.unpack('<3d',paths[0].read_bytes())
        hz = int(CAL['neigh'][key]['spec'].split(':')[1])
        if abs(period*hz-1)<1e-8 and time.perf_counter()>t0+1:
            return dict(pid=pid,uid=uid,period=period,job=job,grid=t0)
    except FileNotFoundError:
        pass

def window(key, neighbour, model, seed, arm, pos):
    assert GOV.read_text().strip()=='nvhost_podgov' and active(key)==neighbour
    if subprocess.run(['systemctl','--user','is-active','--quiet','edge-rag-model.service']).returncode == 0:
        raise RuntimeError('busy board')
    adm = CAL['admission'][model]
    assert adm['admit_yielding']
    sat = adm['sat_dvfs']
    rows,_,cells = base.charac2(model)
    prof = base.profile2(rows,adm['sat_1020'])
    occ = {k:v['g'] for k,v in prof.items()}
    task = base.spec_of(model)['task']
    slo = base.SLO[task]
    fixed = base.parse(CAL['fixed_design'][model])
    table = {L:fixed for L in base.LOADS}
    ytab = {L:base.yield_config2(cells[('lat_gpu',L)],base.YP[task]) for L in base.LOADS}
    on = arm!='fixed'
    hints = base.yieldrt11.Hints11(pll_on=arm=="full",j_adapt=arm=="full",backend='c',active_gate=True)
    made = []
    calls = Counter()
    base.use_pipeline11_r30(slo,base.MARGIN*slo,hints,occ,sat,'comity-'+arm if on else 'fixed-no-yield',made)
    factory = base.R.Pipeline
    def wrap(*a,**kw):
        pipe = factory(*a,**kw)
        original = pipe.gate
        def gate(req, placement, mode):
            actual = mode
            calls[(str(req.t['phase']),mode,actual)] += 1
            return original(req,placement,actual)
        pipe.gate = gate
        return pipe
    base.R.Pipeline = wrap
    base.R.Stressors = External
    ctl = base.C.Fixed(fixed)
    if on:
        ctl = base.Announced10(ctl,table,slo,hints,sat,ytable=ytab,pipe=lambda:made[0],sat_gate=True,reset_on_ann=True)
    ctl.name = arm
    args = SimpleNamespace(model=model,slo=None,ctl_period=.25,max_workers=5,max_depth=6,
                           gpu_stressor='yolov8n_fp32',runtime='pipeline',stress_script='cotenant.py')
    phase = dict(dur=8,rate=round(.75*adm['lam_op'],1),gpulat=CAL['neigh'][key]['spec'],lat=key)

    raw = {}
    def read(kind,t0,t1):
        buf = (SHM/f"eatl_gpu_{neighbour['pid']}").read_bytes()
        x = np.frombuffer(buf[:len(buf)//16*16],'<f8').reshape(-1,2)
        x = x[(x[:,0]>=t0)&(x[:,0]<t1)]
        raw.update(start=t0,end=t1,releases=x[:,0].tolist(),
                   lat=[None if np.isnan(v) else v for v in x[:,1]])
        return x[:,1]
    base.cotenant.read_lat = read
    tr = base.run(args,[phase],ctl,warmup=2.,seed=seed)
    assert active(key)==neighbour and GOV.read_text().strip()=='nvhost_podgov'
    pipe = made[0]
    tr.update(seed=seed,position=pos,service_uid=os.getuid(),tenant=neighbour,raw=raw,
              gate_counts=[[*k,v] for k,v in sorted(calls.items())],stats=pipe.stats,tracking=arm=='full',
              tracker_cpu_ms=hints.tracker_cpu_ms(),pll_updates=hints.pll_updates,governor='nvhost_podgov')
    path = OUT/f'{key}_{model}_{seed}_{arm}.json.gz'
    with gzip.open(path,'xt') as f:
        json.dump(tr,f)
    assert len(tr['records'])==tr['sent']>0 and abs(len(raw['lat'])-8/neighbour['period'])<=2
    print(time.strftime('%T'),path,tr['sent'],len(raw['lat']),tr['pll_updates'],flush=True)

if __name__=='__main__':
    assert not os.getenv('CUDA_MPS_PIPE_DIRECTORY')
    assert select()==json.loads(Path("results/r32_choices.json").read_text())
    OUT.mkdir(exist_ok=True)
    assert not list(OUT.glob('*.gz'))
    try:
        for i,key in enumerate(KEYS):
            send(key)
            for _ in range(150):
                time.sleep(.2)
                nb = active(key)
                if nb: break
            else: raise RuntimeError('second account did not announce')
            for j,model in enumerate(MODELS if i==0 else MODELS[::-1]):
                for seed in (91,92,93):
                    k = (seed+j+i)%3
                    for pos,arm in enumerate(ARMS[k:]+ARMS[:k]):
                        window(key,nb,model,seed,arm,pos)
    finally:
        send('done')
