"""Evaluate a checkpoint on any ascension using the exact same 1,000 held-out seeds as heldout-a0."""
import argparse
from dataclasses import replace
import gzip
from pathlib import Path
import sys

from a0_status import root, run
sys.path.insert(0, str(root / "src/SpireNet/py"))
from spire.actor import TorchPolicy
from spire.tokenize import Tokenizer
from spire.evalpanel import evaluate, load_panel, save_panel, load_policy_net
from spire.schema import ResetFlag
from spire.train import make_hosts, HostSection

import eval_a0 as ea0


def panel_for_asc(asc: int, n: int):
    panel_name = f"heldout-a{asc}"
    path = ea0.out / (panel_name + ".json")
    if not path.exists():
        base = load_panel(ea0.out / "heldout-a0.json")
        panel = replace(base, name=panel_name, ascensions=(asc,))
        save_panel(panel, ea0.out)
    panel = load_panel(path)
    assert len(set(panel.seeds)) == 1000 and 0 < n <= 1000
    assert panel.ascensions == (asc,)
    return replace(panel, seeds=panel.seeds[:n])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ascension", type=int, default=8)
    parser.add_argument("--cycle-ban", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--envs", type=int, default=48)
    parser.add_argument("--weights", choices=["online", "ema"], default="ema")
    parser.add_argument("--mode", choices=["greedy", "sample"], default="greedy")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--checkpoint", type=Path, default=run / "ckpt/latest.pt")
    args = parser.parse_args()

    ea0.out.mkdir(parents=True, exist_ok=True)
    panel = panel_for_asc(args.ascension, args.n)
    dest = ea0.out / panel.name
    dest.mkdir(exist_ok=True)
    tag = args.tag
    assert not (dest / (tag + ".episodes.jsonl")).exists(), f"choose a new tag: {tag}"

    net, tok, version, extra = load_policy_net(
        args.checkpoint, weights=args.weights, vocab_path=ea0.spec.vocab, catalog_path=ea0.spec.catalog
    )
    if args.cycle_ban is not None and args.cycle_ban != tok.config.cycle_ban:
        tok = Tokenizer(tok.vocab, replace(tok.config, cycle_ban=args.cycle_ban))
        net.cycle_ban = tok.layout.cycle_ban
    policy = TorchPolicy(net, tok, mode=args.mode, temperature=1.0, seed=39281, version=version)
    flags = extra.get("actor_reset_flags")
    if flags is not None:
        flags = int(flags) & ~int(ResetFlag.HIDDEN)
    info = dict(
        checkpoint=str(args.checkpoint),
        version=version,
        weights=args.weights,
        ascension=args.ascension,
        cycle_ban=tok.config.cycle_ban,
        mode=args.mode,
        seed=39281,
        temperature=1.0 if args.mode == "sample" else 0.0,
        reset_flags=flags,
    )
    hosts = make_hosts(
        HostSection(real=True, real_config=str(ea0.config)),
        min(args.n, args.envs),
        seed=0,
        log_dir=ea0.out / "host-logs",
        name=tag,
        expected_hashes=(extra["vocab_hash"], extra["catalog_hash"]),
    )
    try:
        with gzip.open(dest / (tag + ".trace.jsonl.gz"), "xt", encoding="utf8", compresslevel=1) as log:
            trace = ea0.Trace(tok.vocab, log)
            res, path = evaluate(
                panel,
                policy,
                tok,
                hosts,
                tag=tag,
                policy_info=info,
                out_dir=ea0.out,
                hosts_info=str(ea0.config),
                max_batch=args.envs,
                max_episode_decisions=5000,
                round_budget_s=2400,
                on_job=trace.start,
                on_decision=trace.record,
                episode_extra=trace.end,
                reset_flags=flags,
            )
    finally:
        for h in hosts:
            h.close()
    assert not res.partial and len(res.episodes) == args.n
    assert {x["seed"] for x in res.episodes} == set(panel.seeds)
    print(f"A{args.ascension}", version, round(res.seconds, 1), res.decisions, res.summary["all"], path)


if __name__ == "__main__":
    main()
