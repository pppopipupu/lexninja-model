"""Evaluate a fixed A0 seed panel in real hosts, retaining every combat choice for analysis."""
import argparse
from dataclasses import replace
import gzip
import json
from pathlib import Path
import sys

from a0_status import root,run,read
sys.path.insert(0,str(root/'src/SpireNet/py'))
from spire.actor import TorchPolicy
from spire.tokenize import Tokenizer
from spire.evalpanel import evaluate, make_panel, load_panel, save_panel, load_policy_net
from spire.host import real_host_spec
from spire.schema import (ActionCol as AC, CardCol as CC, CreatureCol as EC, SeatCol as SC,
                          IntentCol as IC, RelicCol as RC, PotionCol as PC, RefCol, RefCategory,
                          G, Kind, Verb, Table, ResetFlag, MapNodeCol, OptionCol, OptionKind,
                          EventFlag, ItemZone)
from spire.train import make_hosts,HostSection

out=root/'evaluation/a0-5m'
character='LEX_NINJA2_CHARACTER_LEX_NINJA2'
panel_name='heldout-a0'
config=root/'src/SpireNet/py/configs/hosts/lexninja.toml'
spec=real_host_spec(config)

def panel_for(n):
    path=out/(panel_name+'.json')
    if not path.exists():
        save_panel(make_panel(panel_name,1000,[character],[0],rng_seed=70322019),out)
    panel=load_panel(path)
    assert len(set(panel.seeds))==1000 and 0<n<=1000
    train_seeds={x['seed'] for x in read(run/'episodes.jsonl')}
    assert not set(panel.seeds).intersection(train_seeds), 'Training seed overlap'
    return replace(panel,seeds=panel.seeds[:n])

class Trace:
    def __init__(self,vocab,log):
        self.vocab=vocab
        self.log=log
        self.cache={}
        self.frames={}
        self.relics={}
        self.job={}
        self.completed=0

    def start(self,env,job):
        if job:
            self.frames[env]=[]
            self.relics[env]=[]
            self.job[env]=job.seed

    def name(self,cat,key):
        pair=(cat,int(key))
        if pair not in self.cache:
            self.cache[pair]=self.vocab.name(*pair) if 0<=pair[1]<len(self.vocab.categories[cat].entries) else 'UNKNOWN'
        return self.cache[pair]

    def _option_ref_name(self,f,option):
        rt=int(option[OptionCol.REF_TABLE])
        rr=int(option[OptionCol.REF_ROW])
        if rr>=0:
            if rt==Table.RELICS:
                tbl=f.table(Table.RELICS)
                if rr<len(tbl):
                    return self.name('relic',tbl[rr,RC.RELIC_ID])
            elif rt==Table.CARDS:
                tbl=f.table(Table.CARDS)
                if rr<len(tbl):
                    return self.name('card',tbl[rr,CC.CARD_ID])
            elif rt==Table.POTIONS:
                tbl=f.table(Table.POTIONS)
                if rr<len(tbl):
                    return self.name('potion',tbl[rr,PC.POTION_ID])
        return None

    def _option_relics(self,f,option):
        ref=self._option_ref_name(f,option)
        if ref and int(option[OptionCol.REF_TABLE])==Table.RELICS:
            return [ref]
        out=[]
        off=int(option[OptionCol.REF_OFF])
        cnt=int(option[OptionCol.REF_CNT])
        if cnt>0 and off>=0:
            refs=f.table(Table.REFS)
            for idx in range(off,min(off+cnt,len(refs))):
                if int(refs[idx,RefCol.CATEGORY])==RefCategory.RELIC:
                    out.append(self.name('relic',refs[idx,RefCol.VOCAB_ID]))
        return out

    def _sync_relics(self,env,f):
        rtbl=f.table(Table.RELICS)
        if len(rtbl)==0:
            return
        owned=[self.name('relic',r[RC.RELIC_ID]) for r in rtbl if int(r[RC.ZONE])==ItemZone.OWNED]
        if owned:
            self.relics[env]=owned

    def record(self,env,f,i):
        self._sync_relics(env,f)
        g=f.glob
        kind=int(g[G.KIND])
        a=f.actions[i]
        verb=Verb(int(a[AC.VERB])).name
        floor=int(g[G.TOTAL_FLOOR])
        if kind!=Kind.COMBAT:
            if kind in (Kind.REST,Kind.CARD_REWARD,Kind.MAP,Kind.REWARD,Kind.EVENT,Kind.TREASURE,Kind.SHOP):
                def describe(row):
                    src=int(row[AC.SRC_ROW])
                    table=int(row[AC.SRC_TABLE])
                    if src>=0 and table==Table.CARDS and row[AC.VERB]==Verb.PICK_OFFER_CARD:
                        return self.name('card',f.table(Table.CARDS)[src,CC.CARD_ID])
                    if src>=0 and table==Table.MAP_NODES:
                        return self.name('enum:MapPointType',f.table(Table.MAP_NODES)[src,MapNodeCol.POINT_TYPE])
                    if src>=0 and table==Table.OPTIONS:
                        option=f.table(Table.OPTIONS)[src]
                        ok=int(option[OptionCol.KIND])
                        if ok==OptionKind.REST_OPTION:
                            return self.name('rest_option',option[OptionCol.KEY_ID])
                        if ok==OptionKind.CARD_REWARD_ALT:
                            return self.name('card_reward_alt',option[OptionCol.KEY_ID])
                        if ok==OptionKind.REWARD_ITEM:
                            return self.name('enum:RewardType',option[OptionCol.KEY_ID])
                        if ok==OptionKind.EVENT_OPTION:
                            kname=self.name('event_option_key',option[OptionCol.KEY_ID])
                            if kname=='RELIC_OPTION':
                                rels=self._option_relics(f,option)
                                if rels:
                                    return f'RELIC_OPTION:{rels[0]}'
                            return kname
                        if ok==OptionKind.TREASURE_RELIC:
                            ref=self._option_ref_name(f,option)
                            return ref if ref else self.name('relic',option[OptionCol.KEY_ID])
                        if ok==OptionKind.SHOP_ENTRY:
                            sec=self.name('shop_section',option[OptionCol.KEY_ID])
                            ref=self._option_ref_name(f,option)
                            price=int(option[OptionCol.PRICE])
                            return f'{sec}:{ref}@{price}' if ref else f'{sec}@{price}'
                    return Verb(int(row[AC.VERB])).name
                rec=dict(floor=floor,kind=Kind(kind).name,action=describe(a),
                         legal=[describe(row) for row in f.actions],verb=verb)
                if kind==Kind.REST:
                    seat=f.table(Table.SEATS)[0]
                    rec['hp']=int(seat[SC.HP])
                    rec['max_hp']=int(seat[SC.MAX_HP])
                elif kind==Kind.EVENT:
                    rec['act']=int(g[G.ACT_INDEX])
                    rec['event']=self.name('event',g[G.EVENT_ID])
                    rec['page']=self.name('event_page',g[G.EVENT_PAGE_KEY])
                    rec['ancient']=bool(int(g[G.EVENT_FLAGS])&int(EventFlag.ANCIENT))
                    opt_relics={}
                    for row in f.actions:
                        if int(row[AC.SRC_TABLE])==Table.OPTIONS and int(row[AC.SRC_ROW])>=0:
                            opt=f.table(Table.OPTIONS)[int(row[AC.SRC_ROW])]
                            rels=self._option_relics(f,opt)
                            if rels:
                                opt_relics[describe(row)]=rels
                    if opt_relics:
                        rec['opt_relics']=opt_relics
                elif kind==Kind.TREASURE:
                    rec['act']=int(g[G.ACT_INDEX])
                elif kind==Kind.SHOP:
                    seat=f.table(Table.SEATS)[0]
                    rec['act']=int(g[G.ACT_INDEX])
                    rec['gold']=int(seat[SC.GOLD])
                elif kind==Kind.REWARD:
                    rels=[]
                    for row in f.actions:
                        if int(row[AC.SRC_TABLE])==Table.OPTIONS and int(row[AC.SRC_ROW])>=0:
                            opt=f.table(Table.OPTIONS)[int(row[AC.SRC_ROW])]
                            if int(opt[OptionCol.KIND])==OptionKind.REWARD_ITEM:
                                rels.extend(self._option_relics(f,opt))
                    if rels:
                        rec['relics']=rels
                self.frames[env].append(rec)
            return
        seat=f.table(Table.SEATS)[0]
        cards=f.table(Table.CARDS)
        names={}
        for row in f.actions:
            if row[AC.VERB]==Verb.PLAY_CARD:
                k=int(row[AC.SRC_ROW])
                if k not in names:
                    names[k]=self.name('card',cards[k,CC.CARD_ID])
        intents=f.table(Table.INTENTS)
        dmg=sum(int(x[IC.HITS])*max(0,int(x[IC.DMG_SEAT0])) for x in intents)
        foe=f.table(Table.CREATURES)
        alive=[(j,int(x[EC.HP]),int(x[EC.BLOCK])) for j,x in enumerate(foe) if x[EC.HITTABLE] and x[EC.SEAT]<0]
        action=verb
        upgrade=0
        cost=-1
        if a[AC.VERB]==Verb.PLAY_CARD:
            k=int(a[AC.SRC_ROW])
            action=names[k]
            upgrade=int(cards[k,CC.UPGRADE_LEVEL])
            cost=int(cards[k,CC.ENERGY_COST])
        self.frames[env].append(dict(kind='COMBAT',floor=floor,act=int(g[G.ACT_INDEX]),
            room=self.name('enum:RoomType',g[G.ROOM_TYPE]),turn=int(g[G.COMBAT_ROUND]),
            hp=int(seat[SC.HP]),block=int(seat[SC.BLOCK]),energy=int(seat[SC.ENERGY]),incoming=dmg,
            kela=int(g[G.LEX_KELA]),spent=int(g[G.LEX_KELA_SPENT]),played=int(seat[SC.CARDS_PLAYED_TURN]),
            foes=alive,target=int(a[AC.TGT_ROW]),legal=list(names.values()),verb=verb,action=action,
            cost=cost,upgrade=upgrade,potion=any(x[AC.VERB]==Verb.USE_POTION for x in f.actions)))

    def end(self,record):
        env=record['env']
        assert self.job[env]==record['seed']
        frames=self.frames.pop(env)
        relics=self.relics.pop(env,[])
        self.log.write(json.dumps(dict(seed=record['seed'],result=record['result'],relics=relics,frames=frames),
                                  separators=(',',':'))+'\n')
        self.completed+=1
        if self.completed%100==0:
            print('completed',self.completed,flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cycle-ban',action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--n',type=int,default=1000)
    parser.add_argument('--envs',type=int,default=32)
    parser.add_argument('--weights',choices=['online','ema'],default='ema')
    parser.add_argument('--mode',choices=['greedy','sample'],default='greedy')
    parser.add_argument('--tag',default='final-ema-greedy')
    parser.add_argument('--checkpoint',type=Path,default=run/'ckpt/latest.pt')
    args=parser.parse_args()
    out.mkdir(parents=True,exist_ok=True)
    panel=panel_for(args.n)
    dest=out/panel_name
    dest.mkdir(exist_ok=True)
    tag=args.tag
    assert not (dest/(tag+'.episodes.jsonl')).exists(), 'choose a new tag'
    net,tok,version,extra=load_policy_net(args.checkpoint,weights=args.weights,
                                         vocab_path=spec.vocab,catalog_path=spec.catalog)
    if args.cycle_ban is not None and args.cycle_ban!=tok.config.cycle_ban:
        # Reuse the checkpoint weights and only apply SpireNet's existing menu-loop mask at inference.
        tok=Tokenizer(tok.vocab,replace(tok.config,cycle_ban=args.cycle_ban))
        net.cycle_ban=tok.layout.cycle_ban
    policy=TorchPolicy(net,tok,mode=args.mode,temperature=1.,seed=39281,version=version)
    flags=extra.get('actor_reset_flags')
    if flags is not None:
        flags=int(flags)&~int(ResetFlag.HIDDEN)
    info=dict(checkpoint=str(args.checkpoint),version=version,weights=args.weights,cycle_ban=tok.config.cycle_ban,
              mode=args.mode,seed=39281,temperature=1. if args.mode=='sample' else 0.,reset_flags=flags)
    hosts=make_hosts(HostSection(real=True,real_config=str(config)),min(args.n,args.envs),seed=0,
                     log_dir=out/'host-logs',name=tag,expected_hashes=(extra['vocab_hash'],extra['catalog_hash']))
    try:
        with gzip.open(dest/(tag+'.trace.jsonl.gz'),'xt',encoding='utf8',compresslevel=1) as log:
            trace=Trace(tok.vocab,log)
            res,path=evaluate(panel,policy,tok,hosts,tag=tag,policy_info=info,out_dir=out,hosts_info=str(config),
                              max_batch=args.envs,max_episode_decisions=5000,round_budget_s=2400,
                              on_job=trace.start,on_decision=trace.record,episode_extra=trace.end,reset_flags=flags)
    finally:
        for h in hosts:
            h.close()
    assert not res.partial and len(res.episodes)==args.n
    assert {x['seed'] for x in res.episodes}==set(panel.seeds)
    print(version,res.seconds,res.decisions,res.summary['all'],path)

if __name__=='__main__':
    main()
