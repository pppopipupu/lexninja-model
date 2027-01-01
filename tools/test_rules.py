"""Integration tests. The isolated host uses a fixture deck. Never use it for training."""
from dataclasses import replace
import random
import numpy as np
from smoke import (cfg,root,HostProcess,char,check_rules,tok,v,Tokenizer,action_name,
                   Table,CardCol,CreatureCol,G,ActionCol,Result)
from spire.schema import SeatCol,PowerCol

fixture=replace(cfg,command=(cfg.command[0],str(root/'src/SpireNet/host/out/rule-probe/bin/SpireHost.dll'),
                            *cfg.command[2:]),log_path=str(root/'logs/fixture-server.log'))
def combat(h,seed):
    f=h.reset(seed,[char])
    for _ in range(12):
        if f.glob[G.IN_COMBAT]:
            return f
        f=h.step(0)
    raise AssertionError(seed)

def pick(f,name):
    return next(i for i,a in enumerate(f.actions) if action_name(f,a).endswith(name))

def cost(f,name):
    a=f.actions[pick(f,name)]
    return int(f.table(Table.CARDS)[a[ActionCol.SRC_ROW],CardCol.ENERGY_COST])

def status(f):
    return tuple(map(int, (f.glob[G.LEX_KELA],f.glob[G.LEX_KELA_SPENT],
                           f.table(Table.SEATS)[0,SeatCol.ENERGY])))

def hp(f):
    return int(f.table(Table.CREATURES)[1:,CreatureCol.HP].sum())

def play(h,f,name):
    x=h.step(pick(f,name))
    print(name,status(f),'->',status(x),'damage',hp(f)-hp(x))
    return x

def rules(h):
    f=combat(h,43)
    assert status(f)==(2,0,3) and cost(f,'NAMI_YOYO')==2
    x=play(h,f,'HOLY_LITTLE_STORM')
    assert hp(f)-hp(x)==21 and status(x)==(0,1,2)
    assert not any(action_name(x,a).endswith('NAMI_YOYO') for a in x.actions)
    y=play(h,x,'END_TURN')
    assert status(y)==(0,0,3)
    f=combat(h,44)
    x=play(h,f,'NAMI_YOYO')
    assert status(x)==(1,1,1)
    y=play(h,x,'YI_CUT')
    assert hp(x)==hp(y) and status(y)==(1,1,1)
    assert sorted((int(p[PowerCol.OWNER_ROW]),int(p[PowerCol.AMOUNT])) for p in y.table(Table.POWERS)
                  if v.name('power',int(p[PowerCol.POWER_ID]))=='VULNERABLE_POWER')==[(1,1),(2,1)]
    f=combat(h,44)
    x=play(h,f,'SHAKE_SHAKE_HANDS')
    assert cost(x,'NAMI_YOYO')==1
    y=play(h,x,'NAMI_YOYO')
    assert status(y)==(2,1,2)
    z=play(h,y,'YI_CUT')
    assert status(z)==(0,1,2) and hp(y)-hp(z)==14
    x=play(h,z,'HOLY_LITTLE_STORM')
    assert status(x)==(0,1,1) and hp(z)-hp(x)==7
    print('fixture checks passed')

def parity(h):
    assert tok.native
    alt=Tokenizer(v,native=False)
    rng=random.Random(70)
    count=0
    for seed in range(42,58):
        f=h.reset(seed,[char],ascension=(seed%2)*10)
        group=[]
        for _ in range(1500):
            if not f.is_terminal:
                group.append(f)
            if len(group)==8 or f.is_terminal:
                if group:
                    native=tok.encode_batch(group)
                    other=alt.encode_batch(group)
                    for name in ('types','raw','rel','edges','counts','cond','history'):
                        assert np.array_equal(getattr(native,name),getattr(other,name)),(seed,count,name)
                    count+=len(group)
                    group=[]
            if f.is_terminal:
                break
            f=h.step(rng.randrange(len(f.actions)))
        assert f.is_terminal and f.result in (Result.WIN,Result.LOSS)
    print('native vs numpy parity',count,'frames, 16 complete episodes')
if __name__=='__main__':
    with HostProcess(fixture) as h:
        rules(h)
    with HostProcess(cfg) as h:
        check_rules(h)
        parity(h)
    print('PASS')
