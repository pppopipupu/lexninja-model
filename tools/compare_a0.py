"""Fixed-seed pair summaries for the A0 evaluations."""
import json
from statistics import mean
from pathlib import Path
from analyze_a0 import dest,out,episode_stats

def compare(a,b):
    def load(tag):
        data=json.loads((dest/(tag+'.json')).read_text(encoding='utf8'))
        return {x['seed']:x for x in data['episodes']}
    left,right=load(a),load(b)
    seeds=sorted(left.keys()&right.keys())
    assert len(seeds)==min(len(left),len(right))
    x,y=([m[s] for s in seeds] for m in (left,right))
    diffs=[p['floor']-q['floor'] for p,q in zip(x,y)]
    return dict(left=a,right=b,n=len(seeds),left_stats=episode_stats(x),right_stats=episode_stats(y),
                left_only=sum(p['result']=='win' and q['result']!='win' for p,q in zip(x,y)),
                right_only=sum(q['result']=='win' and p['result']!='win' for p,q in zip(x,y)),
                mean_floor_difference=round(mean(diffs),2),higher=sum(d>0 for d in diffs),lower=sum(d<0 for d in diffs))

if __name__=='__main__':
    pairs={}
    for tag in ['final-online-sample','final-raw-64','early-ema-64']:
        data=compare('final-ema-greedy',tag)
        print(tag,data['n'],data['left_stats']['results'],data['right_stats']['results'],data['mean_floor_difference'])
        pairs[tag]=data
    (out/'paired.json').write_text(json.dumps(pairs,indent=2),encoding='utf8')

