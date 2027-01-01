"""Summarize measured post-warmup performance from Run-Pilot logs."""
import json
import csv
from pathlib import Path
from statistics import mean,median
root=Path(__file__).resolve().parent.parent
logs=root/'logs'
gpu=json.loads((logs/'bench-gpu.json').read_text())
def table(name,rows):
    with (logs/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print((logs/name).read_text())
rows=[]
for d,h,ff in sorted(set((r['d'],r['heads'],r['ffn']) for r in gpu)):
    sel=[x for x in gpu if (x['d'],x['heads'],x['ffn'])==(d,h,ff)]
    def val(key,train=True):
        return round(mean(x[key] for x in sel if x['train']==train),3)
    rows.append(dict(width=d,heads=h,head=d//h,ff=ff,params=sel[0]['params'],infer_ms=val('fwd_ms',False),
                     fwd_ms=val('fwd_ms'),bwd_ms=val('bwd_ms'),train_sps=round(val('rate'))))
table('dimensions.csv',rows)
rows=[]
for f in sorted([*logs.glob('b-*.log'),*logs.glob('bw*.log')],key=lambda p:p.stat().st_mtime):
    path=Path(f.read_text(encoding='utf8').splitlines()[0].removeprefix('Pilot directory '))
    metrics=[json.loads(x) for x in (path/'metrics.jsonl').read_text().splitlines()]
    if metrics[-1].get('reason')!='max_updates':
        print('unfinished',f.stem)
        continue
    st=json.loads((path/'train_state.json').read_text())
    learn=[x for x in metrics if x['kind']=='learner']
    cut=learn[3]
    learn=learn[4:]
    end=learn[-1]
    t=end['elapsed']-cut['elapsed']
    tr=[x for x in metrics if x['kind']=='train' and cut['elapsed']<x['elapsed']<=end['elapsed'] and x['batch_mean']]
    util=[x['gpus'][0] for x in metrics if x['kind']=='gpu' and cut['elapsed']<x['elapsed']<=end['elapsed']]
    rows.append(dict(name=f.stem,updates=st['updates'],seen=st['samples_seen'],elapsed=round(st['elapsed'],2),
        cold=round(st['samples_seen']/st['elapsed']),warm=round((end['samples_seen']-cut['samples_seen'])/t),
        train_pct=round(sum(x['time_train'] for x in learn)*100/t,1),
        wait_pct=round(sum(x['wait_s'] for x in learn)*100/t,1),
        train_s=round(mean(x['time_train'] for x in learn),3),
        stale_drop=end['ring']['stale_dropped_samples'],
        dropped_pct=round(100*end['ring']['stale_dropped_samples']/end['ring']['put_samples'],3),
        avg_kl=round(mean(x['approx_kl'] for x in learn),6),
        staleness=round(mean(x['staleness_mean'] for x in learn),2),
        batch=round(median(x['batch_mean'] for x in tr),2),
        host_ms=round(median(x['host_latency_ms_p50'] for x in tr),2),
        infer_ms=round(median(x['infer_ms_p50'] for x in tr),2),
        gpu=round(mean(x['util'] for x in util)) if util else '',
        gpu_peak_mb=round(max((x['mem_used_mb'] for x in util),default=0)),
        errors=sum(st[k] for k in ['errors','aborted','crashes','overflow'])+
               sum(x['illegal_chosen']+x['nonfinite_skipped'] for x in metrics if x['kind']=='learner'),
        run=path.name))
table('throughput.csv',rows)

