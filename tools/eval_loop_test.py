"""Test inference-time looped-layer scaling (core_repeats=6) on the 1,000 held-out A10 seeds."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import sys

import torch

import eval_a0 as ea0
import eval_asc as easc

sys.path.insert(0, str(ea0.root / "src/SpireNet/py"))
from spire.actor import TorchPolicy
from spire.evalpanel import evaluate, load_policy_net
from spire.schema import ResetFlag
from spire.train import HostSection, make_hosts


def paired_mcnemar(base_path: Path, curr_eps: list[dict]) -> dict:
    base = json.loads(base_path.read_text(encoding="utf-8"))
    bmap = {e["seed"]: e for e in base["episodes"]}
    cmap = {e["seed"]: e for e in curr_eps}
    bw = oc = ob = bl = 0
    fl_diffs = []
    for seed, be in bmap.items():
        ce = cmap[seed]
        b_win = be["result"] == "win"
        c_win = ce["result"] == "win"
        if b_win and c_win:
            bw += 1
        elif c_win and not b_win:
            oc += 1
        elif b_win and not c_win:
            ob += 1
        else:
            bl += 1
        fl_diffs.append(ce["floor"] - be["floor"])
    net = oc - ob
    z = net / math.sqrt(oc + ob) if (oc + ob) > 0 else 0.0
    return {
        "both_win": bw,
        "only_curr_win": oc,
        "only_base_win": ob,
        "both_loss": bl,
        "net_wins": net,
        "mcnemar_z": round(z, 2),
        "floor_diff_mean": round(sum(fl_diffs) / len(fl_diffs), 2),
    }


def run_schedule(ckpt: Path, asc: int, weights: str, n: int, envs: int, tag: str, step_map: list[int], base_json: Path | None):
    panel = easc.panel_for_asc(asc, n)
    net, tok, version, extra = load_policy_net(
        ckpt, weights=weights, vocab_path=ea0.spec.vocab, catalog_path=ea0.spec.catalog
    )
    old_emb = net.loop_step_emb
    assert old_emb is not None, "Expected loop_step_emb on lex-rdt-8m"
    idx = torch.tensor(step_map, dtype=torch.long, device=old_emb.weight.device)
    new_emb = torch.nn.Embedding(
        len(step_map), old_emb.embedding_dim, device=old_emb.weight.device, dtype=old_emb.weight.dtype
    )
    with torch.no_grad():
        new_emb.weight.copy_(old_emb.weight.index_select(0, idx))
    net.loop_step_emb = new_emb
    net.config = replace(net.config, core_repeats=len(step_map))

    policy = TorchPolicy(net, tok, mode="greedy", temperature=1.0, seed=39281, version=version)
    flags = extra.get("actor_reset_flags")
    if flags is not None:
        flags = int(flags) & ~int(ResetFlag.HIDDEN)
    info = dict(
        checkpoint=str(ckpt),
        version=version,
        weights=weights,
        ascension=asc,
        mode="greedy",
        seed=39281,
        temperature=0.0,
        reset_flags=flags,
        core_repeats=len(step_map),
        loop_step_map=step_map,
    )
    hosts = make_hosts(
        HostSection(real=True, real_config=str(ea0.config)),
        min(n, envs),
        seed=0,
        log_dir=ea0.out / "host-logs",
        name=tag,
        expected_hashes=(extra["vocab_hash"], extra["catalog_hash"]),
    )
    try:
        res, path = evaluate(
            panel,
            policy,
            tok,
            hosts,
            tag=tag,
            policy_info=info,
            out_dir=ea0.out,
            hosts_info=str(ea0.config),
            max_batch=envs,
            max_episode_decisions=5000,
            round_budget_s=2400,
            reset_flags=flags,
        )
    finally:
        for h in hosts:
            h.close()
    assert not res.partial and len(res.episodes) == n
    s = res.summary["all"]
    act2 = sum(e["act"] >= 1 for e in res.episodes)
    act3 = sum(e["act"] >= 2 for e in res.episodes)
    print(
        f"[{tag}] step_map={step_map} | {s['wins']}/{s['n']} ({s['win_rate']*100:.2f}%, "
        f"CI [{s['lo']*100:.2f}%, {s['hi']*100:.2f}%]) | act2={act2} act3={act3} "
        f"floor={s['mean_floor']:.2f} | {res.seconds:.1f}s | failures={s['failures']}",
        flush=True,
    )
    if base_json and base_json.exists():
        pm = paired_mcnemar(base_json, res.episodes)
        print(f"  vs baseline ({base_json.name}): {pm}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--ascension", type=int, default=10)
    p.add_argument("--weights", choices=["ema", "online"], default="ema")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--envs", type=int, default=48)
    p.add_argument("--prefix", default="rdt8m-85m-a10-ema")
    p.add_argument("--base-json", type=Path, default=None)
    args = p.parse_args()

    schedules = [
        ("loop6-clamp", [0, 1, 2, 3, 3, 3]),
        ("loop6-mid", [0, 1, 1, 2, 2, 3]),
    ]
    for suffix, smap in schedules:
        run_schedule(
            args.checkpoint,
            args.ascension,
            args.weights,
            args.n,
            args.envs,
            f"{args.prefix}-{suffix}",
            smap,
            args.base_json,
        )


if __name__ == "__main__":
    main()
