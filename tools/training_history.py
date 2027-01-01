"""Pair each training episode with its last actor policy version. Validation uses a fixed policy separately."""
import csv
import json
from collections import defaultdict
from statistics import mean
from a0_status import root,read,run
from analyze_a0 import out,episode_stats

def summarize():
    metrics=list(read(run/'metrics.jsonl'))
    updates=[x for x in metrics if x['kind']=='learner']
    last=updates[-1]
    versions={x['version']:x['samples_seen'] for x in updates}
    versions[0]=0
    games=[x for x in read(run/'episodes.jsonl') if x['result']!='shutdown']
    results=episode_stats(games)
    # The supervisor appends logs on resume, but the shared memory ring is new.
    snapshots=[prev['ring'] for prev,next_ in zip(updates,updates[1:])
               if prev['ring']['put_samples']>next_['ring']['put_samples']]+[last['ring']]
    grads={k:sum(s[k] for s in snapshots) for k in snapshots[0]}
    assert grads['taken_samples']==last['samples_seen']
    results['rings']=snapshots
    results['menu_only_samples']=sum(x['samples'] for x in updates
        if set(x['sample_counts_by_kind']) <= {'REWARD','CARD_REWARD'})
    results['combat_samples']=sum(x['sample_counts_by_kind'].get('COMBAT',0) for x in updates)
    before=json.loads((run/'before-cycle-ban/train_state.json').read_text())
    results['boundary']=dict(version=before['version'],samples=before['samples_seen'])
    for field in ['before','after']:
        subset=[x for x in games if (x['version_last']<before['version'])==(field=='before')]
        if subset:
            results[field]=episode_stats(subset)
    results.update(samples=last['samples_seen'],updates=last['updates'],consumed=grads['taken_samples'],
                   stale=grads['stale_dropped_samples'],entered=grads['put_samples'],
                   nonfinite=sum(x['nonfinite_skipped'] for x in updates),
                   illegal=sum(x['illegal_chosen'] for x in updates),last=episode_stats(games[-1000:]))
    wins=[x for x in games if x['result']=='win']
    if wins:
        results['first_win']={**wins[0], 'seen_at_version':versions[wins[0]['version_last']]}
    results['saved']=[{k:x[k] for k in ['samples_seen','version','reason']} for x in metrics if x['kind']=='checkpoint']
    groups=defaultdict(list)
    for x in games:
        groups[min(9,versions[x['version_last']]//500000)].append(x)
    rows=[]
    for idx,group in sorted(groups.items()):
        stats=episode_stats(group)
        rows.append(dict(samples_start=idx*500000,samples_end=min((idx+1)*500000,last['samples_seen']) if idx<9 else last['samples_seen'],
                         games=len(group),wins=stats['wins'],losses=stats['results'].get('loss',0),
                         act2=stats['act2'],act3=stats['act3'],mean_floor=stats['mean_floor'],
                         mean_elites=stats['elite_wins'],mean_decisions=stats['decisions']))
    out.mkdir(exist_ok=True,parents=True)
    results['windows']=rows
    with (out/'training.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out/'training.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
    print('results',results['results'],'latest',results['last']['results'],'stale',results['stale'])
    print((out/'training.csv').read_text())
    return results
if __name__=='__main__':
    summarize()
