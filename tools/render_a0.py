"""Bundle the progress dashboard and representative action traces as an offline report."""
from pathlib import Path
from collections import defaultdict,Counter
import gzip
import json
import statistics
import sys
from analyze_a0 import root,run,label,dest,out
from training_history import summarize

labels={'END_TURN':'结束回合','USE_POTION':'使用药水','DISCARD_POTION':'丢弃药水'}
rooms={'Monster':'普通战斗','Boss':'Boss','Elite':'精英','Event':'事件'}

def describe(x):
    name=x['action']
    text=labels.get(name,label(name))
    if x['upgrade']>0:
        text+='+'+str(x['upgrade'])
    if x['target']>0:
        text+=' → '+str(x['target'])+' 号'
    return text

def battles(frames):
    rows=defaultdict(list)
    for x in frames:
        if x['kind']!='COMBAT':
            continue
        key='第 '+str(x['floor'])+' 层 · '+rooms.get(x['room'],x['room'])
        options=Counter(label(s) for s in x['legal'])
        hand='、'.join(s+(' × '+str(n) if n>1 else '') for s,n in options.items()) or '—'
        foes=' / '.join(f'{i}号 {hp}'+(f' (+{b})' if b else '') for i,hp,b in x['foes'])
        rows[key].append([x['turn'],f"{x['hp']} / {x['block']} / {x['incoming']}",
                          f"{x['energy']} / {x['kela']}",foes,describe(x),hand])
    return [dict(label=k,rows=v) for k,v in rows.items()]

def pack(tag,name):
    data=json.loads((dest/(tag+'.analysis.json')).read_text(encoding='utf8'))
    records=json.loads((dest/(tag+'.json')).read_text(encoding='utf8'))['episodes']
    data['incomplete']=data['n']-data['wins']-data['results'].get('loss',0)
    data['name']=name
    data['top']=[[label(k),n,data['used'][k],data['playable'][k]]
                 for k,n in Counter(data['plays']).most_common(9)]
    done=sorted([x for x in records if x['result'] in ('win','loss')],key=lambda r:int(r['seed_id']))
    losses=[r for r in done if r['result']=='loss']
    selected={}
    victory=next((x for x in done if x['result']=='win'),None)
    if victory:
        selected[victory['seed']]='通关样本'
    if losses:
        selected[min(losses,key=lambda r:abs(r['floor']-data['median_floor']))['seed']]='接近中位楼层的败局'
        selected[max(losses,key=lambda r:r['floor'])['seed']]='走得最远的败局'
        selected[min(losses,key=lambda r:r['floor'])['seed']]='较早结束的败局'
    if tag=='final-ema-greedy':
        selected['MG4P4TDKV1AX']='连续防御案例 · 第 2 层第 3 回合'
    traces={}
    with gzip.open(dest/(tag+'.trace.jsonl.gz'),'rt',encoding='utf8') as stream:
        for line in stream:
            g=json.loads(line)
            if g['seed'] in selected:
                traces[g['seed']]=battles(g['frames'])
    records={x['seed']:x for x in done}
    data['games']=[dict(seed=k,title=text+' · 第 '+str(records[k]['floor'])+' 层',battles=traces[k])
                   for k,text in selected.items() if traces[k]]
    assert data['games']
    return {k:data[k] for k in ('n','wins','act2','act3','mean_floor','median_floor','name',
                               'interval','totals','incomplete','top','games')}

def build(tags,filename):
    hist=summarize()
    data=dict(history=hist['windows'],modes=[pack(tag,name) for tag,name in tags],
              lead=f"{hist['samples']:,} 个学习样本 · {hist['updates']:,} 次 PPO 更新 · 7.95M 参数循环 Transformer")
    tpl=(Path(__file__).resolve().parent/'a0_template.html').read_text(encoding='utf8')
    target=out/filename
    target.write_text(tpl.replace('__RESULTS__',json.dumps(data,ensure_ascii=False).replace('<',r'\u003c')),encoding='utf8')
    print(target,target.stat().st_size)

if __name__=='__main__':
    if '--probe' in sys.argv:
        build([('early-ema-64','早期 EMA · 贪心 · 64 局')],'early.html')
    else:
        build([('final-ema-greedy','最终 EMA · 贪心 · 防循环 · 1,000 局'),
               ('final-online-sample','最终在线权重 · 采样 · 防循环 · 256 局'),
               ('final-raw-64','最终 EMA · 贪心 · 无防循环 · 64 局'),
               ('early-ema-64','早期 EMA · 贪心 · 64 局')],'A0.html')
