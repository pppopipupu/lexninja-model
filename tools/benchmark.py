"""GPU-only timing on synthetic single-player combat observations. No game, file I/O or PPO in timed region."""
import sys
from pathlib import Path
import argparse
import time
import numpy as np
import torch

root = Path(__file__).resolve().parent.parent
repo = root / 'reference' / 'spirenet-192d5c650e8156481db515c67fc5fa182e6c7a13'
sys.path.insert(0, str(repo / 'py'))
from spire.model import SpireNet, ModelConfig, PRESETS
from spire.proto import parse_frame
from spire.schema import Kind
from spire.synth import FrameGen, random_frame
from spire.tokenize import Tokenizer, batch_to
from spire.vocab import Catalog, Vocab, make_synthetic_catalog

parser = argparse.ArgumentParser()
parser.add_argument('--small', action='store_true')
small = parser.parse_args().small
buckets = (48,80,112) if small else (80,112)
cases = ((False,8),(False,16),(False,32),(True,128)) if small else ((False,64),(True,256))
torch.manual_seed(12)
torch.set_num_threads(2)
print(sys.version, torch.__version__, torch.cuda.get_device_name(), np.__version__)
vocab = Vocab.load(repo / 'host/vocab/vocab.json')
catalog = Catalog(make_synthetic_catalog(vocab, seed=1), vocab)
tok = Tokenizer(vocab)
gen = FrameGen(vocab, catalog.hash)
rng = np.random.default_rng(12)
samples = [tok.encode(parse_frame(random_frame(gen, rng, Kind.COMBAT))) for _ in range(128)]

class RepeatCore(torch.nn.ModuleList):
    def __iter__(self):
        for index in (0,1,2,1,2,1,2,1,2,3):
            yield self[index]

def measure(label, cfg, repeat):
    net = SpireNet(tok.layout,cfg,catalog)
    if repeat:
        # Registered four times total. Reuse the same pair with a full backward pass.
        net.blocks = RepeatCore(list(net.blocks))
        with torch.no_grad():
            for block in net.blocks.children():
                block.proj.weight.mul_((4/10)**0.5)
                block.ff2.weight.mul_((4/10)**0.5)
    net.cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-5, fused=True)
    print(label, net.n_params, 'params', flush=True)
    for tokens in buckets:
        group = [s for s in samples if tok.shape_of([s]).tokens == tokens]
        for train, size in cases:
            net.train(train)
            chunk = [group[i % len(group)] for i in range(size)]
            batch = batch_to(tok.collate(chunk), 'cuda')
            def step():
                if train:
                    opt.zero_grad(set_to_none=True)
                with torch.set_grad_enabled(train), torch.autocast('cuda',dtype=torch.bfloat16):
                    y = net(batch)
                    loss = y['value'].square().mean() - y['logits'].log_softmax(-1)[:,0].mean()
                if train:
                    loss.backward()
                    opt.step()
                return loss
            for _ in range(6):
                loss = step()
            assert loss.isfinite().item()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            times = []
            for _ in range(3):
                start = time.perf_counter()
                for _ in range(20):
                    loss = step()
                torch.cuda.synchronize()
                times.append((time.perf_counter()-start)/20)
            assert loss.isfinite().item()
            seconds = np.median(times)
            print(tokens,'train' if train else 'infer',size,round(size/seconds),'samples/s',
                  round(seconds*1000,2),'ms/batch',round(torch.cuda.max_memory_allocated()/2**30,2),
                  'GiB allocated peak', 'trial_ms', [round(t*1000,2) for t in times], flush=True)

cfg8 = ModelConfig(d_model=320,n_layers=4,n_heads=10,d_ff=1504)
measure('loop8',cfg8,True)
if not small:
    measure('flat8',cfg8,False)
    measure('flat4',PRESETS['4m'],False)

