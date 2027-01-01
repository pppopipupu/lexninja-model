"""Single-GPU PPG pilot (independent critic). Synchronous, single player, no auxiliary HP/floor labels."""
import argparse
import copy
import json
import time
import numpy as np
import torch
from smoke import HostProcess, cfg, tok, v, root, catalog, char, batch_to, Result
from spire.model import SpireNet, PRESETS, GraphRunner
from spire.rewards import RoomIds, RewardConfig, frame_facts
from spire.rollout import GAEConfig, RolloutStore, SegmentRing, build_batch
from spire.trainstep import clipped_surrogate

GAE = GAEConfig(gamma=1.,lam=.99,macro_micro=True,lam_macro=.99,lam_micro=.99,stitch_segments=True)

def now():
    torch.cuda.synchronize()
    return time.perf_counter()

def optimizer(net):
    return torch.optim.AdamW(net.parameters(),lr=1e-4,eps=1e-5,weight_decay=0.,fused=True)

def step(net,opt,loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()

def forward(net, x):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        return net(x)

def distribution(out):
    raw=out['logits'].float()
    lp=raw.log_softmax(-1)
    return lp.masked_fill(raw.isneginf(),0.),lp.exp()

def kl(old, new):
    lp,p=old
    return (p*(lp-new[0])).sum(-1)

def collect(host, policy, critic, seed, version, minimum):
    ring=SegmentRing()
    store=RolloutStore(ring.put,RoomIds.from_vocab(v),rewards=RewardConfig(gamma=1.))
    games=0
    while ring.n_samples<minimum:
        f=host.reset(seed+games,[char])
        store.begin_episode(0,(char,),seed_id=seed+games)
        for _ in range(4000):
            if f.is_terminal:
                break
            s=tok.encode(f)
            out=policy([s])
            value=out if policy is critic else critic([s])
            lp,p=distribution(out)
            a=int(torch.multinomial(p[0],1))
            assert a<len(f.actions)
            assert store.add_step(0,frame_facts(f),s,a,float(lp[0,a]),float(value["value"][0]),version)
            f=host.step(a)
        assert f.is_terminal and f.result in (Result.WIN,Result.LOSS)
        store.end_episode(0,frame_facts(f))
        games+=1
    return build_batch(ring.take(ring.n_samples),GAE,version),games

def collate(samples):
    return batch_to(tok.collate(samples),'cuda')

def train_policy(rb,pi,critic,opt,vopt,rng):
    adv=rb.advantages
    real=adv[rb.n_legal>1]
    adv=(adv-real.mean())/(real.std()+1e-8)
    for ids in np.array_split(rng.permutation(len(rb)),int(np.ceil(len(rb)/64))):
        x=collate([rb.samples[i] for i in ids])
        target=torch.as_tensor(rb.returns[ids],device='cuda')
        old=torch.as_tensor(rb.logp[ids],device='cuda')
        a=torch.as_tensor(rb.actions[ids],device='cuda')
        mask=torch.as_tensor(rb.n_legal[ids]>1,device='cuda')
        out=forward(pi,x)
        lp,p=distribution(out)
        r=(lp.gather(1,a[:,None]).squeeze(1)-old).exp()
        obj=clipped_surrogate(r,torch.as_tensor(adv[ids],device='cuda'),.2,None)
        loss=((.01*(lp*p).sum(-1)-obj)*mask).sum()/mask.sum().clamp_min(1)
        if pi is critic:
            step(pi,opt,loss+.25*(out['value']-target).square().mean())
        else:
            step(pi,opt,loss)
            step(critic,vopt,.5*(forward(critic,x)['value']-target).square().mean())

@torch.no_grad()
def freeze(pi,buffer):
    # Collect the complete reference distribution before the first auxiliary optimizer step.
    packs=[]
    for i in range(0,len(buffer),64):
        rows=buffer[i:i+64]
        x=collate([s for s,t in rows])
        target=torch.as_tensor(np.array([t for s,t in rows]),device='cuda')
        anchor=distribution(forward(pi,x))
        packs.append((x,target,anchor))
    return packs

@torch.no_grad()
def evaluate(pi,critic,packs):
    rows=[]
    for x,target,anchor in packs:
        out=forward(pi,x)
        delta=kl(anchor,distribution(out))
        rows.append(torch.stack([delta,(out['value']-target).square(),
                                 (forward(critic,x)['value']-target).square()],1))
    values=torch.cat(rows)
    assert values.isfinite().all()
    return dict(kl=float(values[:,0].mean()),p95_kl=float(values[:,0].quantile(.95)),
                aux_mse=float(values[:,1].mean()),critic_mse=float(values[:,2].mean()))

def auxiliary(pi,aux,critic,vopt,packs,epochs,beta,seed):
    # Auxiliary Adam is separate from the policy optimizer. The same state persists across phases.
    t=now()
    rng=np.random.default_rng(seed)
    for _ in range(epochs):
        for i in rng.permutation(len(packs)):
            x,target,anchor=packs[i]
            out=forward(pi,x)
            loss=.5*(out['value']-target).square().mean()+beta*kl(anchor,distribution(out)).mean()
            step(pi,aux,loss)
            step(critic,vopt,.5*(forward(critic,x)['value']-target).square().mean())
    elapsed=now()-t
    return dict(beta=beta,seconds=elapsed,**evaluate(pi,critic,packs))

def experiment(host,args,phasic):
    torch.manual_seed(args.seed)
    rng=np.random.default_rng(args.seed)
    pi=SpireNet(tok.layout,PRESETS['lex-bw-8m'],catalog).cuda().eval()
    critic=copy.deepcopy(pi) if phasic else pi
    policy=GraphRunner(pi,tok)
    value=GraphRunner(critic,tok) if phasic else policy
    opt=optimizer(pi)
    aux=optimizer(pi) if phasic else None
    vopt=optimizer(critic) if phasic else None
    result=dict(mode='PPG' if phasic else 'PPO',samples=0,games=0,
                sampling_s=0.,policy_s=0.,aux_s=0.,phases=[])
    for phase in range(args.phases):
        buffer=[]
        for update in range(args.period):
            version=phase*args.period+update
            start=now()
            rb,games=collect(host,policy,value,args.seed+1000*version,version,args.samples)
            t=now()
            train_policy(rb,pi,critic,opt,vopt,rng)
            result['policy_s']+=now()-t
            result['samples']+=len(rb)
            result['games']+=games
            result['sampling_s']+=t-start
            buffer.extend(zip(rb.samples,rb.returns.copy()))
        entry=dict(phase=phase,samples=len(buffer))
        if phasic:
            rng.shuffle(buffer)
            t=now()
            packs=freeze(pi,buffer)
            entry['anchor_s']=now()-t
            entry['before']=evaluate(pi,critic,packs)
            assert abs(entry['before']['kl'])<1e-6
            # Paired ablation on exactly the same frozen targets, weights and batch order.
            pi0,aux0,critic0,vopt0=copy.deepcopy((pi,aux,critic,vopt))
            entry['no_clone']=auxiliary(pi0,aux0,critic0,vopt0,packs,args.epochs,0.,phase)
            del pi0,aux0,critic0,vopt0
            entry['clone']=auxiliary(pi,aux,critic,vopt,packs,args.epochs,args.beta,phase)
            result['aux_s']+=entry['anchor_s']+entry['clone']['seconds']
            del packs
        result['phases'].append(entry)
        print(result['mode'],entry,flush=True)
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--period',type=int,default=2)
    parser.add_argument('--epochs',type=int,default=2)
    parser.add_argument('--phases',type=int,default=2)
    parser.add_argument('--samples',type=int,default=384)
    parser.add_argument('--beta',type=float,default=1.)
    parser.add_argument('--seed',type=int,default=1917)
    args=parser.parse_args()
    assert min(args.period,args.epochs,args.phases,args.samples)>0 and args.beta>0
    with HostProcess(cfg) as host:
        results=[experiment(host,args,mode) for mode in [False,True]]
    path=root/f'logs/ppg-{args.seed}-{args.samples}.json'
    path.write_text(json.dumps(dict(config=vars(args),results=results),indent=2,allow_nan=False))
    print(path)

