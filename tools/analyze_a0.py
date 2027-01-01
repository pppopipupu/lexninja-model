"""Compute turn-level opportunities rather than counting one legal action per target."""
from collections import Counter, defaultdict
import argparse
import gzip
from itertools import groupby
import json
from statistics import mean,median
from a0_status import root,run,read

out=root/'evaluation/a0-5m'
dest=out/'heldout-a0'
prefix='LEX_NINJA2_CARD_'
cut,shake,strike,defend=[prefix+x for x in ('YI_CUT','SHAKE_SHAKE_HANDS','STRIKE_NINJA','DEFEND_NINJA')]
zh=json.loads((root/'src/LexNinja2/LexNinja2/localization/zhs/cards.json').read_text(encoding='utf-8-sig'))
def label(name):
    return zh.get(name+'.title',name.removeprefix(prefix))

def percentage(n,d):
    return round(100*n/d,2) if d else None

def episode_stats(games):
    n=len(games)
    return dict(n=n,wins=sum(x['result']=='win' for x in games),results=dict(Counter(x['result'] for x in games)),
                act2=sum(x['act']>=1 for x in games),act3=sum(x['act']>=2 for x in games),
                mean_floor=round(mean(x['floor'] for x in games),2),median_floor=median(x['floor'] for x in games),
                max_floor=max(x['floor'] for x in games),elite_wins=round(mean(x['elites_won'] for x in games),3),
                decisions=round(mean(x['decisions'] for x in games),1),
                death_by_room=Counter(x['room'] for x in games if x['result']=='loss'),
                foes_at_loss=Counter('+'.join(x['enemies']) for x in games if x['result']=='loss').most_common(8))

def analyze(tag):
    raw=json.loads((dest/(tag+'.json')).read_text())
    records={x['seed']:x for x in raw['episodes']}
    assert len(records)==len(raw['episodes']) and not raw['partial']
    assert not ({x['seed'] for x in read(run/'episodes.jsonl')} & set(records))
    result=episode_stats(raw['episodes'])
    result.update(policy=raw['policy'],interval=[raw['summary']['all'][k] for k in ('lo','hi')])
    totals=Counter()
    plays=Counter()
    offered=Counter()
    picked=Counter()
    playable=Counter()
    used=Counter()
    first=Counter()
    route=Counter()
    rests=Counter()
    seen=set()
    caps=[]
    rewards=Counter()
    examples=defaultdict(list)
    def note(k,seed,turn):
        if len(examples[k])<5:
            examples[k].append(dict(seed=seed,turn=turn))
    with gzip.open(dest/(tag+'.trace.jsonl.gz'),'rt',encoding='utf8') as log:
        for line in log:
            game=json.loads(line)
            seed=game['seed']
            assert seed not in seen and game['result']==records[seed]['result']
            seen.add(seed)
            # A looping episode must not dominate the card-frequency estimates.
            if game['result'] not in ('win','loss'):
                caps.append(dict(seed=seed,result=game['result'],floor=records[seed]['floor'],
                    last=[(x['kind'],x['action']) for x in game['frames'][-6:]]))
                continue
            combat=[]
            for x in game['frames']:
                k=x['kind']
                if k=='COMBAT':
                    combat.append(x)
                elif k=='MAP':
                    route[x['action']]+=1
                    if any(s.upper()=='ELITE' for s in x.get('legal',[])) and len(set(x['legal']))>1:
                        totals['elite_option']+=1
                        totals['elite_chosen']+=int(x['action'].upper()=='ELITE')
                elif k=='REST':
                    rests[x['action']]+=1
                    legal_r=x.get('legal',[])
                    if 'HEAL' in legal_r and 'SMITH' in legal_r:
                        totals['rest_choice']+=1
                        totals['heal']+=int(x['action']=='HEAL')
                        totals['smith']+=int(x['action']=='SMITH')
                        totals['rest_restore']+=int(x['action']=='RESTORE')
                        totals['rest_other']+=int(x['action'] not in ('HEAL','SMITH','RESTORE'))
                        rest_opts={s for s in legal_r if s not in ('PROCEED','USE_POTION','DISCARD_POTION')}
                        if rest_opts=={'HEAL','SMITH'}:
                            totals['rest_choice_2opt']+=1
                            totals['heal_2opt']+=int(x['action']=='HEAL')
                            totals['smith_2opt']+=int(x['action']=='SMITH')
                elif k=='REWARD':
                    rewards[x['action']]+=1
                elif k=='CARD_REWARD' and 'legal' in x:
                    totals['reward_prompts']+=1
                    offered.update(set(s for s in x['legal'] if s.startswith(prefix)))
                    if x['verb']=='PICK_OFFER_CARD':
                        totals['picks']+=1
                        picked[x['action']]+=1
            for key,group in groupby(combat,key=lambda x:(x['floor'],x['turn'])):
                turn=list(group)
                start=turn[0]
                options=set(s for x in turn for s in x['legal'])
                seq=[x['action'] for x in turn if x['verb']=='PLAY_CARD']
                totals['turns']+=1
                plays.update(seq)
                playable.update(options)
                used.update(set(seq))
                totals['plays']+=len(seq)
                if options:
                    totals['turns_legal']+=1
                if start['turn']==1:
                    if shake in start['legal'] and strike in start['legal'] and shake in seq and strike in seq:
                        totals['strike_shake']+=1
                        totals['strike_before_shake']+=int(seq.index(strike)<seq.index(shake))
                    totals['openings']+=1
                    first[seq[0] if seq else 'NO_PLAY']+=1
                    if shake in start['legal'] and cut in start['legal'] and start['kela']>=2:
                        totals['pair']+=1
                        totals['pair_shake_first']+=int(bool(seq) and seq[0]==shake)
                        if shake in seq and cut in seq:
                            totals['both']+=1
                            totals['cut_before_shake']+=int(seq.index(cut)<seq.index(shake))
                        totals['pair_cut_first']+=int(bool(seq) and seq[0]==cut)
                if cut in start['legal'] and strike in start['legal'] and start['kela']>=2:
                    totals['attack_pair']+=1
                    if cut in seq and strike in seq:
                        totals['attack_both']+=1
                        totals['cut_before_strike']+=int(seq.index(cut)<seq.index(strike))
                if defend in start['legal'] and strike in start['legal']:
                    label0='danger' if start['incoming']>start['block'] else 'safe'
                    totals[label0]+=1
                    totals[label0+'_defend']+=int(defend in seq)
                    totals[label0+'_strike']+=int(strike in seq)
                    if key[0]==2 and start['turn']==1:
                        totals['opening_'+label0]+=1
                        totals['opening_'+label0+'_defend']+=int(defend in seq)
                        totals['opening_'+label0+'_strike']+=int(strike in seq)
                if start['kela']>=2 and cut in start['legal']:
                    totals['can_cut']+=1
                    totals['chose_cut']+=int(cut in seq)
                if any(x['potion'] for x in turn):
                    totals['potion_option']+=1
                    totals['potion_turn']+=int(any(x['verb']=='USE_POTION' for x in turn))
                for x in turn:
                    if x['action']==cut:
                        totals['cut']+=1
                        totals['cut_with_kela']+=int(x['kela'] >= (1 if x['upgrade'] else 2))
                    if x['action']==strike and len(x['foes'])>1:
                        hp={j:h+b for j,h,b in x['foes']}
                        if x['target'] in hp and min(hp.values())!=max(hp.values()):
                            totals['targetable']+=1
                            totals['weak_target']+=int(hp[x['target']]==min(hp.values()))
                    if x['action']=='USE_POTION':
                        totals['potion_used']+=1
                    if x['action']=='DISCARD_POTION':
                        totals['potion_dropped']+=1
                    if x['action']=='END_TURN':
                        totals['ends']+=1
                        totals['spent']+=int(x['spent'])
                        totals['energy_left']+=int(x['energy']>0)
                        totals['legal_end']+=int(bool(x['legal']))
                        if x['legal'] and x['energy']>0:
                            totals['early_end']+=1
                            if x['incoming']>x['block'] and defend in x['legal']:
                                totals['pass_defend']+=1
                                note('pass_defend',seed,turn)
                        if x['incoming']>x['block'] and defend in x['legal']:
                            totals['end_with_defend']+=1
                if cut in seq and strike in seq and start['turn']==1 and cut in start['legal'] and strike in start['legal'] and start['kela']>=2:
                    note('cut_strike',seed,turn)
                if cut in seq and shake in seq and strike in seq and start['turn']==1:
                    note('opening',seed,turn)
                if cut in seq and strike in seq and seq.index(cut)>seq.index(strike):
                    note('late_cut',seed,turn)
                if start['incoming']==0 and defend in seq and strike in start['legal']:
                    note('safe_defend',seed,turn)
                if start['incoming']>0 and defend in seq and strike in seq:
                    note('balanced',seed,turn)
                if 'END_TURN'==turn[-1]['action'] and shake in turn[-1]['legal'] and strike in seq:
                    note('skip_shake',seed,turn)
    assert seen==set(records)
    result.update(caps=caps,rewards=rewards,totals=totals,plays=plays,playable=playable,used=used,offered=offered,picked=picked,
                  opening_card=first,route=route,rest=rests)
    (dest/(tag+'.analysis.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    (dest/(tag+'.examples.json')).write_text(json.dumps(examples,ensure_ascii=False,indent=2),encoding='utf8')
    print(tag,result['n'],result['wins'],result['act2'],result['act3'],result['mean_floor'],result['results'])
    print(dict(totals))
    print('plays',[(label(x),n) for x,n in plays.most_common(10)])
    print('picks',[(label(x),n,offered[x]) for x,n in picked.most_common(10)])
    print('opening',[(label(x),n) for x,n in first.most_common(7)])
    print('route',route,'rest',rests)
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tags',nargs='+')
    for tag in parser.parse_args().tags:
        analyze(tag)

