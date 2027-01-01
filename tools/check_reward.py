"""Verify terminal HP shaping and floor deltas against the pinned upstream S47 configuration."""
from pathlib import Path
import json
import math
import sys

root = Path(__file__).resolve().parent.parent
py = root / 'reference' / 'spirenet-192d5c650e8156481db515c67fc5fa182e6c7a13' / 'py'
sys.path.insert(0, str(py))
from spire.rewards import Facts, RewardConfig, RoomIds, episode_targets
from spire.schema import MsgType, Result, Kind

s47 = json.loads((py / 'configs/runs/S47-regent-4m-v01140.json').read_text())
cfg = RewardConfig(**{**s47['rewards'], 'gamma': s47['ppo']['gae']['gamma']})
print(cfg)

def example(hp, progress, result):
    states = [
        Facts(MsgType.OBS, Result.IN_PROGRESS, Kind.COMBAT, 1, 0, True, 1.0, 2, False),
        Facts(MsgType.OBS, Result.IN_PROGRESS, Kind.COMBAT, 1, 0, True, hp, 2, False),
        Facts(MsgType.TERMINAL, result, 0, 1 + progress, 0, False, hp if result == Result.WIN else 0, 0, False),
    ]
    targets = episode_targets(states, RoomIds(9, 10), cfg)
    parts = targets.components64
    print(result.name, hp, progress, 'HP steps', parts['hp'].round(5),
          'HP sum', round(parts['hp'].sum(),5), 'total', round(float(targets.rewards.sum()),5))
    assert math.isclose(parts['hp'].sum(), -cfg.hp_coef, abs_tol=1e-9)
    return float(targets.rewards.sum())

for result in (Result.WIN, Result.LOSS):
    a = example(.1, 0, result)
    b = example(.9, 0, result)
    c = example(.9, 1, result)
    assert math.isclose(a,b,abs_tol=1e-6)
    assert math.isclose(c-b,cfg.floor,abs_tol=1e-6)
print('PASS')

