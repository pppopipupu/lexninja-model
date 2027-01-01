from pathlib import Path
import sys
root = Path(__file__).resolve().parent.parent
py = root / "src/SpireNet/py"
sys.path.insert(0, str(py))
from spire.host import HostProcess, HostConfig, real_host_spec
from spire.vocab import Vocab,Catalog
from spire.tokenize import Tokenizer, Ent, batch_to
from spire.schema import CreatureCol, G, Table, CardCol, ActionCol, Verb, Kind, Result

spec = real_host_spec(py / "configs/hosts/lexninja.toml")
v = Vocab.load(spec.vocab)
catalog = Catalog.load(spec.catalog, v)
tok = Tokenizer(v)
char = v.id('character','LEX_NINJA2_CHARACTER_LEX_NINJA2')
assert char > 1
print(f"LexNinja2 id={char} vocab={v.hash & 0xffffffff:08X} catalog={catalog.hash & 0xffffffff:08X}")
cfg = HostConfig(command=spec.command,env=spec.env,expected_hashes=(v.hash,catalog.hash),
                 verify_hashes=True,log_path=str(root / 'logs/server.log'),max_restarts=0)

def action_name(f, a):
    if a[ActionCol.VERB] == Verb.PLAY_CARD:
        row = f.table(Table.CARDS)[a[ActionCol.SRC_ROW]]
        return v.name('card', int(row[CardCol.CARD_ID]))
    return Verb(int(a[ActionCol.VERB])).name


def check_rules(host):
    f = host.reset(42, [char])
    trace = []
    for step in range(7):
        assert not f.is_terminal
        sample = tok.encode(f)
        state = tuple(int(f.glob[key]) for key in (G.LEX_KELA, G.LEX_KELA_SPENT))
        assert state == tuple(sample.raw[0, tok.layout.slot(Ent.GLOBAL,key)]
                              for key in (G.LEX_KELA, G.LEX_KELA_SPENT))
        trace.append(state)
        names = [action_name(f, a) for a in f.actions]
        idx = next((n for n,name in enumerate(names) if name.endswith(('SHAKE_SHAKE_HANDS','YI_CUT'))),0)
        if step == 4:
            assert names[idx].endswith('YI_CUT')
            enemies = f.table(Table.CREATURES)[1:, CreatureCol.HP].sum()
        if step == 5:
            assert f.table(Table.CREATURES)[1:, CreatureCol.HP].sum() < enemies
        f = host.step(idx)
    assert trace[2:] == [(2,0),(3,0),(4,0),(2,1),(2,0)], trace
    print("LotusBox, ShakeShakeHands, turn gain, YiCut damage/spend, no extra gain",trace[2:])
    while not f.is_terminal:
        f = host.step(0)
    assert f.result == Result.LOSS


def check_surrogate():
    import torch
    from spire.learner import PPOConfig, clipped_surrogate

    ratio = torch.tensor([.1, 1., 1.5, 5., 5., .1], requires_grad=True)
    adv = torch.tensor([-2., -2., -2., -2., 2., 2.])
    standard = clipped_surrogate(ratio, adv, .2, None)
    dual = clipped_surrogate(ratio, adv, .2, 3.)
    torch.testing.assert_close(standard, torch.tensor([-1.6,-2.,-3.,-10.,2.4,.2]))
    torch.testing.assert_close(dual, torch.tensor([-1.6,-2.,-3.,-6.,2.4,.2]))
    dual.sum().backward()
    torch.testing.assert_close(ratio.grad, torch.tensor([0.,-2.,-2.,0.,0.,2.]))
    assert 'dual_clip' not in PPOConfig().to_dict()
    for kwargs in [dict(dual_clip=1.),dict(dual_clip=float("nan")),
                   dict(dual_clip=3.,decoupled_clip_anchor=True)]:
        try:
            PPOConfig(**kwargs)
        except ValueError:
            continue
        raise AssertionError(kwargs)
    print("Surrogate values, gradients and config validation passed")


def train_once(host, dual):
    import torch
    from spire.learner import Learner, PPOConfig
    from spire.model import SpireNet, PRESETS, checkpoint, from_checkpoint
    from spire.rollout import RolloutStore, SegmentRing, GAEConfig
    from spire.rewards import RewardConfig, RoomIds, frame_facts

    torch.manual_seed(19)
    torch.set_num_threads(2)
    preset = "lex-bw-8m" if "--tuned" in sys.argv else "lex-loop-8m"
    net = SpireNet(tok.layout, PRESETS[preset], catalog)
    assert net.block_order == (0,1,2,1,2,1,2,1,2,3) and len(net.blocks) == 4
    cfg_ppo = PPOConfig(epochs=1, minibatch=64, micro_batch=32, dual_clip=dual, lr=1e-4,
                        gae=GAEConfig(gamma=1.,lam=.99,macro_micro=True,lam_macro=.99,lam_micro=.99))
    trainer = Learner(net, tok, cfg_ppo, device="cuda", size_fn=lambda s: tok.config.bucket(s.n_tokens))
    ring = SegmentRing()
    store = RolloutStore(ring.put, RoomIds.from_vocab(v), rewards=RewardConfig(gamma=cfg_ppo.gae.gamma))
    net.eval()
    episode = 0
    while ring.n_samples < 128:
        seed = 1000 + episode
        f = host.reset(seed,[char])
        store.begin_episode(0,(char,),seed_id=seed)
        while not f.is_terminal:
            sample = tok.encode(f)
            batch = batch_to(tok.collate([sample]),'cuda')
            with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16):
                out = net(batch)
                lp = out["logits"][0].float().log_softmax(-1)
                a = int(torch.multinomial(lp.exp(),1).item())
            assert store.add_step(0, frame_facts(f), sample, a, float(lp[a]), float(out["value"][0]),trainer.version)
            f = host.step(a)
        assert f.result in (Result.LOSS,Result.WIN)
        store.end_episode(0,frame_facts(f))
        episode += 1
    count = ring.n_samples
    segments = ring.take(count)
    before = net.blocks[1].qkv.weight.detach().clone()
    net.train()
    metrics = trainer.update(segments)
    assert trainer.version == 1 and metrics['illegal_chosen'] == metrics['nonfinite_skipped'] == 0
    assert not torch.equal(before,net.blocks[1].qkv.weight)
    net.eval()
    restored = from_checkpoint(checkpoint(net),tok.layout,catalog).cuda().eval()
    assert restored.block_order == net.block_order
    with torch.no_grad():
        torch.testing.assert_close(net(batch)["logits"], restored(batch)["logits"])
    print(f"dual_clip={dual} params={net.n_params} episodes={episode} samples={count} update={trainer.version}",
          {k:metrics[k] for k in ("approx_kl","clipfrac","dual3_candidates","dual3_frac","illegal_chosen","nonfinite_skipped")}, "checkpoint OK")


if __name__ == "__main__":
    with HostProcess(cfg) as process:
        check_rules(process)
        if '--ppo' in sys.argv:
            check_surrogate()
            train_once(process,None)
            train_once(process,3.)
    print('PASS')

