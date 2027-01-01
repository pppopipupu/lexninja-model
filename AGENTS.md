# AGENTS.md

Repository contract for coding agents working on the LexNinja2 headless Slay the Spire 2 trainer. Read this before changing code; `README.md` is the user-facing Chinese overview.

## What this repository is

A Windows-only training workspace built on a pinned [SpireNet](https://github.com/YuuLuo/spirenet/tree/192d5c650e8156481db515c67fc5fa182e6c7a13) snapshot. A .NET 9 host runs the game logic, Python encodes observations, batches inference, and runs asynchronous PPO. The current character is LexNinja2 (`LEX_NINJA2_CHARACTER_LEX_NINJA2`) in single-player mode; the game client is never started.

## Hard constraints

- Use Git Bash for shell work. Run `.ps1` files with PowerShell 7 (`pwsh`), not Windows PowerShell 5.
- Python for this project is CPython 3.11.13 in a local venv (for example `C:\path\to\venv\Scripts\python.exe`), with PyTorch 2.8.0+cu128 and NumPy 2.2.6. Do not install, upgrade, or swap the interpreter or CUDA stack unless explicitly asked.
- `frozen/` is a read-only 276-file, ~3.3 GB game/mod snapshot. Never edit, add, move, or generate files under it. Verify with `.\scripts\Verify-Snapshot.ps1`; it checks `snapshot/SHA256.csv` and `snapshot/snapshot.json`.
- `reference/` and `src/LexNinja2`, `src/BaseLib-StS2`, `src/STS2-RitsuLib` are upstream/reference trees (the three `src/` mod folders have their own `.git`). Do not rewrite them. Training-specific host changes belong in `src/SpireNet/host/LexNinja.Headless`; Python changes belong in `src/SpireNet/py/spire`.
- The repository root is a Git repository that tracks source, tools, scripts, docs, and snapshot manifests. `.gitignore` covers build caches; `.git/info/exclude` excludes local-only stores: `frozen/`, `reference/`, `deliverables/`, `evaluation/`, `logs/`, `src/SpireNet/runs/`, the three mod `src/` folders (which stay nested repositories, read-only), `.work/`, `.idea/`, `.vs/`, and `.agent/`. Never commit local artifacts; check the staged byte total before `git add -A`.
- `logs/`, `evaluation/`, and `src/SpireNet/runs/` are large generated artifact stores (multiple GB of checkpoints and traces). Do not delete or overwrite them, and do not regenerate reports just to inspect results.
- Evaluation tags are append-only. `eval_a0.py` and `eval_asc.py` refuse to overwrite `<tag>.episodes.jsonl`; always choose a new tag.
- Do not start a new long training run or a 1,000-game evaluation unless the user asks. The 100M run has already completed.

## Layout

| Path | Purpose |
|---|---|
| `scripts/Build-Headless.ps1` | Verify snapshot, build host, export vocab, determinism check, protocol smoke; optional native extensions |
| `scripts/Run-Pilot.ps1` | Short training entry for the legacy `lex-loop-8m` / `lex-bw-8m` presets |
| `scripts/Verify-Snapshot.ps1` | SHA-256 + read-only verification of `frozen/` |
| `tools/smoke.py` | Real-host rule smoke; `--ppo` adds update and checkpoint round-trip |
| `tools/test_rules.py` | Isolated fixture-host rule tests (not for training data) |
| `tools/eval_a0.py`, `tools/eval_asc.py` | Fixed-panel evaluation, A0 and arbitrary ascension |
| `tools/eval_loop_test.py` | Inference-time loop-expansion experiment |
| `tools/analyze_a0.py`, `tools/render_a0.py`, `tools/compare_*.py` | Trace analysis, HTML report, paired comparisons |
| `tools/build_summary_*.py` | Static HTML/JSON summaries under `evaluation/` |
| `tools/bench_*.py`, `tools/benchmark.py`, `tools/experiment_ppg.py` | Microbench and PPG prototype |
| `src/SpireNet/py/spire/model.py` | Model implementation and presets |
| `src/SpireNet/py/spire/train.py`, `learner.py` | Async trainer and PPO learner |
| `src/SpireNet/host/LexNinja.Headless` | Training-only LexNinja2 host integration |
| `src/SpireNet/runs/` | Per-run config, metrics, episodes, checkpoints, weights |
| `evaluation/` | Held-out evaluations and static summaries |
| `docs/` | Version, performance, and phase-one archives |
| `snapshot/` | Snapshot manifest and source metadata used by scripts |

PowerShell entries resolve the repository root as `Split-Path $PSScriptRoot -Parent`; Python tools resolve it as `Path(__file__).resolve().parent.parent`. Preserve those conventions when adding files.

## Current architecture

Preset: `lex-rdt-8m` in `src/SpireNet/py/spire/model.py`. The checkpoint's `extra.model_config` and state dict carry 7,907,003 parameters with the current LexNinja vocab/catalog.

| Component | Value |
|---|---|
| Width / heads | `d_model=320`, 5 heads, head dim 64 |
| FFN | `d_ff=896`, SwiGLU |
| Physical blocks | 4 (`n_layers=4`): prelude 0, shared core 1–2, coda 3 |
| Recurrence | `core_repeats=4`; forward order `0,1,2,1,2,1,2,1,2,3` |
| Loop conditioning | `loop_input_injection` on each core pass; `loop_step_emb` added to FiLM conditioning |
| Normalization | per-head RMSNorm on Q and K before SDPA |
| ID / conditioning | `d_id=64`, `d_cond=64`, `d_static=128` |
| Value head | 51-bin HL-Gauss, `[-0.5, 2.5]`, σ=0.06 |
| Auxiliary head | 3 outputs: win, floors, HP |

The input is an entity-token sequence with type embeddings, learned ID embeddings, static-prior MLPs for card/relic/potion/power/monster, relative links, and FiLM conditions by ascension/seat/character. FORECAST, CALC, and AHEAD rows have separate projections and gates. The policy head scores legal actions pointer-style from source/target/acting-seat states; illegal actions are masked. The value distribution and auxiliary heads share the trunk.

Checkpoint compatibility is strict:

- `extra.model_config` must match the loaded layout, vocab hash, catalog hash, and `actor_reset_flags` (`33540891` for the current run).
- Inference must keep `tokenizer.cycle_ban=true` unless the experiment explicitly studies its removal; the raw model does not reliably exit reward menus.
- Do not load `lex-loop-8m`, `lex-bw-8m`, old 320-wide, or upstream checkpoints into `lex-rdt-8m`. Different widths/hyperparameters are not interchangeable.
- The 100M checkpoint is `src/SpireNet/runs/lex-a0-rdt8m-20m-fix-20261222/ckpt/latest.pt` (EMA in `ema`; online weights in `weights/`).

## Current training configuration

Source: `src/SpireNet/runs/lex-a0-rdt8m-20m-fix-20261222/config.json` and `logs/lex-a10-rdt8m-100m-resume.json`.

| Item | Value |
|---|---|
| Sampling | 1 actor × 56 real hosts, pipe transport, actor and learner on `cuda:0` |
| Learner | 8,192 samples/iteration, ring 65,536, max staleness 8, 16,384 micro tokens |
| PPO | 1 epoch, minibatch 1,024, micro batch 512, clip 0.2, Dual-Clip 3.0 |
| Advantages | V-trace when staleness ≥ 5, macro/micro GAE, γ=0.9998, λ=0.99 |
| Optimizer | AdamW, lr 5e-5, cosine to 30%, warmup 30, `total_updates=13100`, wd 1e-4, grad clip 1.0 |
| Stability | EMA 0.998, BF16, actor and learner CUDA Graphs, `target_kl=0.03`, KL-LR target 0.01 |
| Reward | floor 0.01, elite 0.02, boss 0.1, win 1, death −0.1, `hp_coef=0.0015`; shaping fades over 600 updates to 0.15 |
| Stop rule | `max_samples=100,032,000` |

Training ascension was switched by sample budget: A0 to about 30M, A3 to about 33M, A5 to about 37M, A8 to about 50M, then A10 to 100M. The run name `lex-a0-rdt8m-20m-fix-20261222` is historical; it resumed from the 15M checkpoint and ended at 100M. The final process consumed 85.0M new samples from 15.0M to 100,033,047 in 46,067 s (~12.8 h), 12,993 updates, with 0 errors/crashes and 43 aborted episodes.

## Current status (2026-12-26)

All numbers are EMA weights, greedy actions, the same 1,000 held-out seeds, 5,000-decision cap.

| Benchmark | Checkpoint | Wins | Win rate | 95% CI | Mean floor |
|---|---|---:|---:|---|---:|
| A0 | 85M | 870 / 1,000 | 87.0% | 84.8–88.9% | 46.0 |
| A8 | 85M | 784 / 1,000 | 78.4% | 75.7–80.8% | 43.8 |
| A10 | 85M | 483 / 1,000 | 48.3% | 45.2–51.4% | 40.4 |
| A10 | 100M | 535 / 1,000 | 53.5% | 50.4–56.6% | 41.5 |
| A10, 6 loops, mid map | 100M | 540 / 1,000 | 54.0% | 50.9–57.1% | 41.5 |
| A10, 6 loops, clamp map | 100M | 530 / 1,000 | 53.0% | 49.9–56.1% | 41.5 |

- 100M vs 85M A10 is paired +215/−163 wins, McNemar z=2.67, mean floor +1.07.
- The 6-loop inference expansions are not significant versus the 4-loop baseline (mid z=0.50; clamp z=−0.52). Do not treat them as an improvement.
- A0/A8 at 100M have not been evaluated. Do not claim 100M A0/A8 numbers.
- `evaluation/85m/summary-85m.html` is the 85M aggregate report. `evaluation/100m/summary-100m.html` is the 100M A10 4-loop / 6-loop report; its inputs are under `evaluation/a0-5m/heldout-a10/`. 100M A0/A8 were not evaluated.
- PPG is only a standalone prototype (`tools/experiment_ppg.py`), not integrated into the async trainer.

## Commands

Run from the repository root unless noted.

```powershell
$py = "C:\path\to\venv\Scripts\python.exe"

# Full build/verification (needs .NET 9 SDK and game snapshot; can take minutes)
.\scripts\Build-Headless.ps1 -Python $py

# Rule smoke plus PPO update/checkpoint round-trip
& $py -B .\tools\smoke.py --ppo

# Isolated rule fixture + rule tests
& $py -B .\tools\build_fixture.py
& $py -B .\tools\test_rules.py

# Short pilot on the legacy presets
.\scripts\Run-Pilot.ps1 -Python $py -Updates 4 -Seconds 150
.\scripts\Run-Pilot.ps1 -Python $py -Tuned -Updates 36 -Seconds 240

# A0 / A10 evaluation with the current checkpoint (new tag required)
$ckpt = ".\src\SpireNet\runs\lex-a0-rdt8m-20m-fix-20261222\ckpt\latest.pt"
& $py -B .\tools\eval_a0.py --checkpoint $ckpt --tag <new-tag> --n 1000
& $py -B .\tools\eval_asc.py --checkpoint $ckpt --ascension 10 --tag <new-tag-a10> --n 1000
& $py -B .\tools\analyze_a0.py <new-tag>
```

## Where to change what

- Model architecture: `src/SpireNet/py/spire/model.py` (`ModelConfig`, `PRESETS`, `SpireNet`). Any new preset needs a matching checkpoint config, parameter count, and evaluation baseline.
- Training loop / PPO: `src/SpireNet/py/spire/train.py`, `learner.py`, `rollout.py`, `trainstep.py`.
- Host/game rules: `src/SpireNet/host/LexNinja.Headless` and the pinned `src/SpireNet/host` contracts. The upstream mods are reference only.
- Observed state / tokenizer: `src/SpireNet/py/spire/tokenize.py`, `schema.py`, `vocab.py`; changing the layout invalidates existing checkpoints.
- Evaluation/reporting: `tools/eval_*.py`, `tools/analyze_a0.py`, `tools/build_summary_*.py`.
- Documentation: user-facing `README.md` is Chinese; `AGENTS.md` is English; historical notes stay in `docs/`.

## Verification expectations

- Path-only moves/renames: verify with `python -m py_compile tools/*.py` (or the touched tools), `python -B tools/check_reward.py`, `pwsh -NoProfile -File scripts/Verify-Snapshot.ps1`, and a PowerShell parser check for `.ps1` files. Do not run a full rebuild for path-only edits.
- Host/rules edits: run `tools/build_fixture.py`, `tools/test_rules.py`, and `tools/smoke.py --ppo`; use the real host, not the fixture, for training results.
- Model/checkpoint edits: run `tools/smoke.py --ppo` and at least a small fixed-panel evaluation. Compare paired seeds, not just aggregate win rate.
- Evaluation/report edits: run with a throwaway new tag and a small `--n` first; never overwrite an existing evaluation tag.
- Training throughput claims must separate cumulative sample counters from elapsed time: the final run started at 15.0M samples, so `samples_seen / elapsed` in `train_state.json` is not the throughput of the last process.
