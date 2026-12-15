import argparse, gzip, json
from pathlib import Path
from statistics import mean
from collections import Counter

ROOT=Path(__file__).resolve().parent
ARMS=['fixed-no-yield','comity-nowait','comity-reactive','comity-full','mps-low']
NB=['lat_t1','lat_t2','lat_t3','lat_t4']

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def check_stage(t, key, phase, period):
    idx=phase['phase']
    jobs=[r for r in t['records'] if r['phase']==idx]
    misses=sum(r['dropped'] or r['lat']>t['slo'] for r in jobs)
    frames=t['ct_lat'][str(idx)]['lat_ms']
    late=sum(x is None or x>period for x in frames)
    require(t['phases'][idx]['lat']==phase['nb'] and len(frames)==phase['n'] and
            round(late/len(frames),5)==phase['dmiss_period'], 'neighbour data mismatch')
    require(round(misses/len(jobs),5)==key and (misses/len(jobs)>.02)==(key>.02), 'own miss mismatch')

def analyze(raw=False):
    c=json.loads((ROOT/'results/r30_calib.json').read_text())
    models=c['admitted_models']
    rows=[json.loads(line) for line in (ROOT/'results/r30_admit_stats.jsonl').read_text().splitlines()]
    result={}
    rates={}
    for arm in ARMS:
        sample=[r for r in rows if r['rt']==arm and r['admitted']]
        require(len(sample)==21 and {(r['model'],r['seed']) for r in sample}==
                {(m,s) for m in models for s in (71,72,73)}, 'unbalanced sample')
        hits,by_model,by_neighbour=[],Counter(),Counter()
        for row in sample:
            m,s=row['model'],row['seed']
            if raw:
                with gzip.open(ROOT/f'traces_r30_admit/{m}_{arm}_s{s}.json.gz') as f:
                    t=json.load(f)
                require(len(t['records'])==t['sent'] and round(sum(r['dropped'] or r['lat']>t['slo']
                        for r in t['records'])/t['sent'],5)==row['miss'], 'whole run mismatch')
            stages=list(row['per_phase'].values())
            require(sorted(p['phase'] for p in stages)==[1,3,4,5] and sorted(p['nb'] for p in stages)==NB, 'wrong stages')
            count=0
            for p in stages:
                n=p['nb']
                v=row['own_by_phase'][str(p['phase'])]
                if raw:
                    check_stage(t,v,p,c['neigh'][n]['period_ms'])
                count+=v>.02
                by_model[m]+=v>.02
                by_neighbour[n]+=v>.02

                require(0<p['n']<100000,'ambiguous count')
                late=round(p['dmiss_period']*p['n'])
                require(round(late/p['n'],5)==p['dmiss_period'],'non-integer count')
                rates[arm,m,s,n]=100*late/p['n']
            hits.append(count)
        group=[mean(rates[arm,m,s,n] for m in models for s in (71,72,73)) for n in NB]
        result[arm]=dict(runs_within=sum(r['miss']<=.02 for r in sample),n_runs=len(sample),
             over_by_model=dict(by_model),over_by_neighbour=dict(by_neighbour),phases_over=sum(hits),
             any_over=sum(h>0 for h in hits),neighbour_pct=mean(group),own_pct=100*mean(r['miss'] for r in sample),
             detection_pct=mean(group[:3]),segmentation_pct=group[3],balanced_pct=mean([mean(group[:3]),group[3]]))
    full,react,fixed=ARMS[3],ARMS[2],ARMS[0]
    def delta(a,b,n,exclude=None):
        return mean(rates[a,m,s,n]-rates[b,m,s,n] for m in models if m!=exclude for s in (71,72,73))
    loo={}
    for exc in [None]+models:
        det=mean(delta(full,react,n,exc) for n in NB[:3])
        seg=delta(full,react,NB[3],exc)
        loo[exc or 'none']=dict(detector_pp=det,segmentation_pp=seg,equal_pp=(3*det+seg)/4,
                                balanced_pp=(det+seg)/2,crossover=-det/(seg-det) if det*seg<0 else None)
    return dict(arms=result,exclude_model=loo,exclude_neighbour_full_minus_fixed_pp={
        k:mean(delta(full,fixed,n) for n in NB if n!=k) for k in NB})

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--raw',action='store_true')
    print(json.dumps(analyze(ap.parse_args().raw),sort_keys=True,indent=2))
