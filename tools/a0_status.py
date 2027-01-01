import json
from collections import Counter
from pathlib import Path
from statistics import mean
root=Path(__file__).resolve().parent.parent
run=root/'src/SpireNet/runs/lex-a0-5m-20261221-2300'
def read(path):
    with path.open(encoding='utf8') as rows:
        for row in rows:
            if row.endswith('\n'):
                yield json.loads(row)
if __name__=='__main__':
    history=[x for x in read(run/'metrics.jsonl') if x['kind']=='learner']
    last=history[-1]
    start=history[max(0,len(history)-51)]
    games=list(read(run/'episodes.jsonl'))
    finished=[x for x in games if x['result'] in ('win','loss')]
    rate=(last['samples_seen']-start['samples_seen'])/max(.001,last['elapsed']-start['elapsed'])
    ring=last['ring']
    print(last['updates'],last['samples_seen'],round(last['elapsed']),round(rate),'sps',round((5000000-last['samples_seen'])/max(1,rate)/60,1),'min left')
    print('stale',round(100*ring['stale_dropped_samples']/ring['put_samples'],2),'%','last50 KL',round(mean(x['approx_kl'] for x in history[-50:]),5),'nonfinite',sum(x['nonfinite_skipped'] for x in history),'illegal',sum(x['illegal_chosen'] for x in history))
    print(Counter(x['result'] for x in games), 'furthest',max(x['floor'] for x in games))
    for group in [finished[:1000],finished[-1000:]]:
        print('last version',group[-1]['version_last'],'avg floor',round(mean(x['floor'] for x in group),1),'mean decisions',round(mean(x['decisions'] for x in group)), 'act',Counter(x['act'] for x in group),'victories',sum(x['result']=='win' for x in group))

