"""CPU-only throughput with the host's built-in random policy. No observation IPC, network or learner."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import time

root=Path(__file__).resolve().parent.parent
host=root/'src/SpireNet/host'
def run(i):
    cmd=['dotnet','out/bin/SpireHost/release/SpireHost.dll','--fuzz-runs','--runs','128',
         '--characters','LEX_NINJA2_CHARACTER_LEX_NINJA2','--ascensions','0','--seed-base',str(42+i*128),
         '--vocab-dir','out/lex-vocab','--verbose']
    p=subprocess.run(cmd,cwd=host,env={**os.environ,'SPIRE_LEX':'1','SPIREHOST_GAME_DIR':str(host/'game')},
                     capture_output=True,timeout=180)
    log=root/f'logs/host-{n}-{i}.json'
    log.write_bytes(p.stdout)
    if p.returncode:
        raise RuntimeError(p.stderr[-1024:])
    return json.loads(p.stdout)
for n in [1,12]:
    t=time.perf_counter()
    with ThreadPoolExecutor(n) as pool:
        tests=list(pool.map(run,range(n)))
    elapsed=time.perf_counter()-t
    total=sum(x['decisions']['policy'] for x in tests)
    print(n,elapsed,total,total/elapsed,sum(x['outcomes']['Aborted'] for x in tests),
          sum(x['throughput']['policy_decisions_per_second'] for x in tests),flush=True)
