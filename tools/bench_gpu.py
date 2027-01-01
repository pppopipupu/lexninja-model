"""CUDA graph microbenchmark using real fixed combat batches. No optimizer or host in the timed region."""
from collections import Counter
import json
import random
import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from smoke import HostProcess, cfg, char, tok, catalog, batch_to, G, root
from spire.model import ModelConfig, SpireNet

class Trace(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.kernels = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if 'attention' in str(func) or 'bmm' in str(func):
            self.kernels.add(str(func))
        return func(*args, **(kwargs or {}))

def measure(conf, train, batch, n):
    torch.manual_seed(139)
    net = SpireNet(tok.layout,conf,catalog).cuda().train(train)
    def forward():
        with torch.set_grad_enabled(train),torch.autocast("cuda", dtype=torch.bfloat16):
            y = net(batch)
            return y["value"].square().mean() - y["logits"].log_softmax(-1)[:,0].mean()
    trace = Trace()
    with trace:
        val = forward()
        if train:
            val.backward()
    for _ in range(5):
        net.zero_grad(set_to_none=True)
        val = forward()
        if train:
            val.backward()
    net.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    fwd,bwd=torch.cuda.CUDAGraph(),torch.cuda.CUDAGraph()
    with torch.cuda.graph(fwd,stream=torch.cuda.current_stream()):
        loss = forward()
    fwd.replay()
    if train:
        with torch.cuda.graph(bwd,stream=torch.cuda.current_stream()):
            loss.backward()
    for _ in range(6):
        fwd.replay()
        if train:
            bwd.replay()
    torch.cuda.synchronize()
    events=[]
    for _ in range(60):
        a,b,c=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
        a.record()
        fwd.replay()
        b.record()
        if train:
            bwd.replay()
        c.record()
        events.append((a,b,c))
    torch.cuda.synchronize()
    torch.testing.assert_close(loss,val,rtol=.005,atol=.001)
    if train:
        assert net.blocks[1].qkv.weight.grad.isfinite().all()
    times=np.array([(a.elapsed_time(b), b.elapsed_time(c) if train else 0) for a,b,c in events])
    ms=np.median(times.sum(1))
    return dict(d=conf.d_model,heads=conf.n_heads,head_dim=conf.d_model//conf.n_heads,ffn=conf.d_ff,
                params=net.n_params,kernels=sorted(trace.kernels),batch=n,train=train,
                fwd_ms=float(np.median(times[:,0])),bwd_ms=float(np.median(times[:,1])),
                p50_ms=ms,p90_ms=np.percentile(times.sum(1),90),rate=n*1000/ms)

def main():
    rng=random.Random(19)
    samples=[]
    with HostProcess(cfg) as h:
        for seed in range(42,52):
            f=h.reset(seed,[char])
            while not f.is_terminal:
                if f.glob[G.IN_COMBAT]:
                    samples.append(tok.encode(f))
                f=h.step(rng.randrange(len(f.actions)))
    buckets=Counter(tok.config.bucket(x.n_tokens) for x in samples)
    largest=buckets.most_common(1)[0][0]
    group=[s for s in samples if tok.config.bucket(s.n_tokens)==largest]
    print(torch.cuda.get_device_name(),torch.__version__,torch.cuda.get_device_capability(),buckets)
    cases=[(320,10,1504),(320,10,1536),(320,5,1504),(320,5,1536),
           (384,6,768),(384,3,768),(256,4,2432),(256,2,2432)]
    results=[]
    with torch.cuda.stream(torch.cuda.Stream()):
        for train,n in [(False,8),(True,64)]:
            chunk=[group[i%len(group)] for i in range(n)]
            batch=batch_to(tok.collate(chunk),'cuda')
            shape=tok.shape_of(chunk)
            print(shape)
            for repeat in range(2):
                for d,h,ff in (cases if repeat==0 else reversed(cases)):
                    conf=ModelConfig(d_model=d,n_heads=h,d_ff=ff,n_layers=4,core_repeats=4)
                    row=measure(conf,train,batch,n)
                    row.update(tokens=shape.tokens,repeat=repeat)
                    results.append(row)
                    print(d,h,ff,n,round(row['fwd_ms'],3),round(row['bwd_ms'],3),round(row['rate']),row['kernels'],flush=True)
                    (root/'logs/bench-gpu.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':
    main()
