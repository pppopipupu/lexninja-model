"""Compare a basic attack and basic block when only one unit of energy is left."""
import json,gzip,sys
from collections import Counter, defaultdict
from itertools import groupby
from analyze_a0 import dest,strike,defend,label,prefix

def analyze(tag):
    counts=defaultdict(Counter)
    examples={}
    raw=json.loads((dest/(tag+'.json')).read_text(encoding='utf8'))
    death=Counter((x['act']+1,x['room']) for x in raw['episodes'] if x['result']=='loss')
    print(tag,death)
    with gzip.open(dest/(tag+'.trace.jsonl.gz'),'rt',encoding='utf8') as log:
        for line in log:
            game=json.loads(line)
            if game['result'] not in ('win','loss'):
                continue
            actions=[x for x in game['frames'] if x['kind']=='COMBAT']
            for key,g in groupby(actions,lambda x:(x['floor'],x['turn'])):
                rows=list(g)
                for x in rows:
                    if x['energy']!=1 or not {strike,defend}<=set(x['legal']) or x['action'] not in (strike,defend):
                        continue
                    if x['incoming']==0:
                        risk='zero'
                    elif x['incoming']<=x['block']:
                        risk='covered'
                    else:
                        risk='exposed'
                    counts[risk][label(x['action'])]+=1
                    if key[0]==2:
                        counts['first_battle_'+risk][label(x['action'])]+=1
                        if x['action']==defend and not x['incoming'] and 'overblock' not in examples:
                            examples['overblock']={'seed':game['seed'],'rows':rows}
                    break
    print(dict(counts))
    if examples:
        ex=examples['overblock']
        print(ex['seed'],[(s['turn'],s['energy'],s['incoming'],s['block'],label(s['action']),[label(k) for k in s['legal']]) for s in ex['rows']])
    (dest/(tag+'.energy.json')).write_text(json.dumps(dict(counts=counts,examples=examples),ensure_ascii=False,indent=2),encoding='utf8')
if __name__=='__main__':
    for tag in sys.argv[1:]:
        analyze(tag)

