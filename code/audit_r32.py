import argparse, gzip, json, math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from r32_select import MODELS, NEIGH, select
from r32_sensitivity import require

ROOT = Path(__file__).resolve().parent
CAL = json.loads((ROOT/'results/r30_calib.json').read_text())
SLO = {'mobilenetv3_small':.05,'efficientnet_lite0':.05,'deit_tiny':.05,
       'yolov8n':.1,'yolo11n':.1,'yolov8n_seg':.15,'yolo11n_seg':.15}
FIRST = ('mobilenetv3_small','yolo11n','yolo11n_seg')

def read_window(t, model, key, arm, seed, pos):
    p, = t['phases']
    tenant = t['tenant']
    spec = CAL['neigh'][key]['spec']
    period = 1/int(spec.split(':')[1])
    require((t['args']['model'],p['lat'],t['controller'],t['seed'],t['position'])==
            (model,key,arm,seed,pos),'wrong pairing or order')
    require(tenant['uid']!=t['service_uid'] and t['governor']=='nvhost_podgov','owner or governor')
    require(p['gpulat']==spec and tenant['period']==period and p['dur']==8 and
            p['rate']==round(.75*CAL['admission'][model]['lam_op'],1) and t['slo']==SLO[model], 'wrong scenario')
    raw=t['raw']
    rel,lat=raw['releases'],raw['lat']
    require(abs(raw['end']-raw['start']-8)<.05 and len(rel)==len(lat)>0 and
            all(raw['start']<=v<raw['end'] for v in rel) and
            rel[0]-raw['start']<=period+1e-6 and raw['end']-rel[-1]<=period+1e-6 and
            all(abs(y-x-period)<1e-6 for x,y in zip(rel,rel[1:])), 'missing release')
    require([None if x is None else round(x*1e3,3) for x in lat]==t['ct_lat']['0']['lat_ms'], 'latency log mismatch')
    recs=t['records']
    require(len(recs)==t['sent']==len({r['rid'] for r in recs})>0 and
            all(r['phase']==0 and (r['dropped'] or r['result'] is not None) for r in recs), 'request trace')
    require(t['tracking']==(arm in ('matched','full')) and
            (not t['tracking'] or t['pll_updates']>0), 'wrong tracker')
    calls,actual=Counter(),Counter()
    for ph,mode,entered,n in t['gate_counts']:
        require(ph in ('-1','0') and mode in ('off','react','predict') and n>0,'gate field')
        require(entered==('react' if arm=='matched' and mode=='predict' else mode),'wrong intervention')
        require(arm!='fixed' or mode=='off','fixed policy changed')
        require(arm!='reactive' or mode!='predict','unexpected prediction')
        actual[entered]+=n
        if ph=='0':
            calls[mode]+=n
    require(all(t['stats'][a]==actual[a] for a in ('off','react','predict')) and
            t['stats']['submitted']==sum(actual.values()),'submitted counts')
    submitted=Counter(k[2:] for r in recs for k in r['stages'] if k.startswith('m_'))
    require(submitted==calls,'gate record mismatch')
    tel=t['telemetry']
    require(tel and all(s.get(k) is not None for s in tel for k in ('throttle','clk_cap','gpu_mhz')), 'incomplete telemetry')
    own=sum(r['dropped'] or r['lat']>t['slo'] for r in recs)
    late=sum(x is None or x>period for x in lat)
    return dict(model=model,nb=key,arm=arm,seed=seed,position=pos,rate=p['rate'],arrivals=len(recs),
                own_misses=own,frames=len(lat),frame_misses=late,skips=lat.count(None),own=100*own/len(recs),
                neighbour=100*late/len(lat),predict_requested=calls['predict'],calls=sum(calls.values()),
                above=own*50>len(recs),tracker_cpu_ms=t['tracker_cpu_ms'],updates=t['pll_updates'])

def summarize(rows):
    return dict(n=len(rows),neighbour=mean(r['neighbour'] for r in rows),own=mean(r['own'] for r in rows),
                over=sum(r['above'] for r in rows),pred=sum(r['predict_requested'] for r in rows),
                pred_windows=sum(r['predict_requested']>0 for r in rows),
                calls=sum(r['calls'] for r in rows),cpu=mean(r['tracker_cpu_ms'] for r in rows))

def study(second):
    models=MODELS if second else FIRST
    keys=NEIGH if second else NEIGH[::-1]
    seeds=(91,92,93) if second else (81,82,83)
    folder=ROOT/('traces_r32_transfer' if second else 'traces_r32')
    arms=('fixed','reactive' if second else 'matched','full')
    choices=json.loads((ROOT/'results/r32_choices.json').read_text())
    require(choices==select(),'selection differs from sealed choices')
    windows=[]
    stats=Counter()
    outputs={}
    per=defaultdict(list)
    pids=defaultdict(set)
    owners=set()
    for i,nb in enumerate(keys):
        for j,m in enumerate(models if i==0 else models[::-1]):
            cell=nb+'_'+m
            for seed in seeds:
                ids={}
                for a,arm in enumerate(arms):
                    name=folder/f'{cell}_{seed}_{arm}.json.gz'
                    with gzip.open(name) as f:
                        t=json.load(f)
                    y=read_window(t,m,nb,arm,seed,(a-seed-i-j)%3)
                    windows.append(y)
                    per[cell,arm].append(y)
                    if second and choices[cell]['choice']==arm:
                        per[cell,'table'].append(y)
                    stats.update({x:y[x] for x in ('arrivals','frames','skips')})
                    pids[nb].add(t['tenant']['pid'])
                    owners.add((t['service_uid'],t['tenant']['uid']))
                    for s in t['telemetry']:
                        stats['samples']+=1
                        stats['throttle']+=s['throttle']!=0
                        stats['clk_cap']+=s['clk_cap']!=0
                    ids[arm]={(r['rid'],r['img']) for r in t['records']}
                    for r in t['records']:
                        if r['dropped']:
                            stats['dropped']+=1
                            continue
                        k=(m,r['cfg'].split('-')[0],r['img'])
                        if k in outputs:
                            stats['repeat_outputs']+=1
                            stats['different']+=outputs[k]!=r['result']
                        else:
                            outputs[k]=r['result']
                stats['exact_input_triplets']+=ids['fixed']==ids['full']==ids[arms[1]]
                stats['triplets']+=1
    require(len(list(folder.glob('*.json.gz')))==len(windows),'extra trace')
    require(len(owners)==1 and all(len(pids[n])==1 for n in keys),'unexpected process change')
    cells=sorted({c for c,a in per})
    names=list(arms)+(['table'] if second else [])
    baseline='table' if second else 'full'
    def group(group_cells):
        g={a:[r for c in group_cells for r in per[c,a]] for a in names}
        lines={a:summarize(rows) for a,rows in g.items()}
        for a in arms:
            pairs=list(zip(g[baseline],g[a]))
            lines[a]['paired_delta_pp']=mean(x['neighbour']-y['neighbour'] for x,y in pairs)
            lines[a]['paired_own_delta_pp']=mean(x['own']-y['own'] for x,y in pairs)
            lines[a]['paired_wins']=sum(x['neighbour']<y['neighbour'] for x,y in pairs)
        return lines
    by_cell={c:group([c]) for c in cells}
    if second:
        for c,r in by_cell.items():
            ok=[a for a in arms if r[a]['own']<=2]
            r['hindsight']=min(ok,key=lambda a:r[a]['neighbour']) if ok else None
            r['choice']=choices[c]['choice']
            r['gap_pp']=r['table']['neighbour']-r[r['hindsight']]['neighbour'] if ok else None
    return dict(stats=dict(stats),totals=group(cells),by_neighbour={n:group([c for c in cells if c.startswith(n)]) for n in keys},
                cells=by_cell,windows=windows)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--study',choices=('gate','transfer','both'),default='both')
    opt=ap.parse_args()
    print(json.dumps({s:study(s=='transfer') for s in ('gate','transfer') if opt.study in ('both',s)},
                     sort_keys=True,indent=2,allow_nan=False))
