import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
MODELS = ('efficientnet_lite0','deit_tiny','yolov8n','yolov8n_seg')
NEIGH = ('lat_t4','lat_t1')
LABEL = {'fixed':'fixed-no-yield', 'reactive':'comity-reactive', 'full':'comity-full'}

def select():
    rows = [json.loads(s) for s in (ROOT/'results/r30_admit_stats.jsonl').read_text().splitlines()]
    result = {}
    for model in MODELS:
        for nb in NEIGH:
            anchors = {}
            for arm,rt in LABEL.items():
                sample = [r for r in rows if r['model']==model and r['rt']==rt and r['admitted']]
                if sorted(r['seed'] for r in sample) != [71,72,73]:
                    raise ValueError('missing or duplicate design data')
                points = []
                for r in sample:
                    p, = (v for v in r['per_phase'].values() if v['nb']==nb)
                    points.append((r['own_by_phase'][str(p['phase'])],p['dmiss_period']))
                anchors[arm] = dict(own=mean(x for x,y in points),neighbour=mean(y for x,y in points))
            valid = [a for a in LABEL if anchors[a]['own']<=.02]
            if not valid:
                raise ValueError('no eligible arm, reduce offered rate and profile again')
            best = min(valid,key=lambda a:anchors[a]['neighbour'])
            result[nb+'_'+model] = dict(choice=best,same_user=anchors)
    return result

if __name__ == '__main__':
    print(json.dumps(select(),sort_keys=True,indent=2))
