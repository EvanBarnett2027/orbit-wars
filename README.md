# Orbit Wars Agents

This repository develops two agents for Kaggle's Orbit Wars environment:

1. A deterministic heuristic agent improved through leaderboard replay analysis and fixed-seed tournaments.
2. A PPO self-play agent trained in a vectorized JAX reimplementation of the game and deployed with NumPy.

The repository keeps source, small reusable model assets, and deterministic seed sets in Git; raw replays, parsed tables, training runs, logs, experiment ledgers, and submission archives are generated under the ignored `artifacts/` directory.

## Game Summary

Orbit Wars is a two- or four-player strategy game on a continuous 100 by 100 board with a sun at `(50, 50)`.

- Planets are `[id, owner, x, y, radius, ships, production]`, produce ships while owned, and may rotate around the sun.
- Fleets are `[id, owner, x, y, angle, from_planet_id, ships]`, travel in straight lines, and move faster when they contain more ships.
- An action is `[from_planet_id, angle_in_radians, num_ships]`; an agent returns a list of these actions each turn.
- Fleets are destroyed when they leave the board or cross the sun, and continuous collision detection determines planet impacts.
- Comets are temporary moving planets that spawn during the match and disappear after following their paths.
- The game ends after 500 turns or elimination, and final score is total ships on planets plus ships in fleets.

Fleet speed is:

```text
1 + 5 * (log(ships) / log(1000))^1.5
```

with a maximum speed of `6`.

## Repository Structure

```text
agents/
  heuristic/          deterministic submitted policy
  rl/                 PPO simulator, trainer, and submitted policy
research/
  evaluation/         seeded matches, tournaments, opponents, and score gate
  replays/            replay download, parsing, and strategy analysis
tests/                heuristic and simulator verification
artifacts/            ignored generated data, runs, results, and submissions
```

## Setup

Create or reuse a virtual environment and install the shared dependencies:

```bash
python -m venv .venv
.venv/bin/python -m pip install -U pip
.venv/bin/python -m pip install -r requirements.txt
```

For a CUDA machine, install the CUDA-enabled JAX wheel recommended for that machine after installing the base requirements.

Run the complete test suite:

```bash
.venv/bin/python -m pytest -q
```

## Part 1: Replay-Guided Heuristic Learning

The heuristic agent is a lightweight, deterministic policy intended to remain understandable and safe inside Kaggle's one-second turn budget. It currently scores legal targets using production, capture cost, travel time, distance, enemy ownership, source reserves, and sun-path rejection.

The research loop treats policy code as the learned object:

1. Download strong-player replays.
2. Parse observations and actions into flat tables.
3. Enrich actions with inferred targets, ETA, sun risk, ship fraction, ownership changes, and episode outcomes.
4. Form one tactical hypothesis from the replay evidence.
5. Edit only the heuristic agent or its research tooling.
6. Run unit tests and a small smoke tournament.
7. Run the fixed validation tournament and keep only changes that pass the frozen score gate.

### Replay Pipeline

Kaggle credentials and at least one competition submission are required to discover other teams through the episode graph.

```bash
# Download public episodes from top teams.
.venv/bin/python -m research.replays.download

# Produce player_turns.csv and actions.csv.
.venv/bin/python -m research.replays.parse

# Produce actions_enriched.csv and episode_summaries.csv.
.venv/bin/python -m research.replays.analyze
```

The default locations are:

```text
artifacts/replays/raw/       downloaded episode JSON
artifacts/replays/tables/    parsed and enriched CSV tables
```

Replay analysis is useful for measuring opening production, target quality, ship sizing, multi-launch frequency, comet timing, aggression, and how winning players turn production leads into eliminations.

### Evaluation Loop

Run one match:

```bash
.venv/bin/python -m research.evaluation.run_match \
  --agent-a agents/heuristic/main.py \
  --agent-b research/evaluation/opponents/production_weighted.py \
  --seed 42
```

Run a smoke tournament:

```bash
.venv/bin/python -m research.evaluation.run_tournament \
  --candidate agents/heuristic/main.py \
  --seeds smoke \
  --opponents random,league \
  --status smoke \
  --note "sanity check"
```

Establish a baseline or validate a candidate:

```bash
.venv/bin/python -m research.evaluation.run_tournament \
  --candidate agents/heuristic/main.py \
  --seeds validation \
  --opponents random,league \
  --status baseline \
  --note "current heuristic baseline"
```

Tournament results append to `artifacts/evaluation/results.tsv`. The score gate rejects increased invalid actions or timeouts, keeps a mean-reward improvement of at least `0.05`, or keeps a score-difference improvement of at least `1000` when mean reward remains stable.

The seed roles are:

- `smoke`: a tiny check for crashes and obvious regressions.
- `train`: fast iteration seeds that may guide development.
- `validation`: the fixed keep/discard gate.
- `blind`: a rarely used held-out audit against seed overfitting.

## Part 2: PPO Self-Play

The RL path replaces hand-authored strategy with a neural policy trained through self-play.

### State And Actions

The board is padded to 40 planet slots. Each planet receives ownership, normalized position, orbital, size, production, ship-count, and incoming-fleet features; global features summarize game progress, ship balance, production balance, rotation, and fleet activity.

For each owned planet, the policy selects a target planet or hold plus a send fraction of `25%`, `50%`, or `100%`. The decoder predicts intercept positions for rotating planets and masks sun-crossing routes.

### Network And Reward

The network uses a per-planet MLP, masked mean/max pooling, a pointer-style target head, a send-fraction head, and a scalar value head. Reward is the per-turn change in ship advantage divided by `300`, plus a terminal win/loss bonus.

### Training

The JAX simulator vectorizes thousands of two-player games and runs PPO with self-play plus frozen historical snapshots to reduce strategy cycling.

```bash
# CPU pipeline check; writes to artifacts/runs/dev unless overridden.
.venv/bin/python -m agents.rl.train --smoke \
  --run-dir artifacts/runs/smoke

# GPU training.
.venv/bin/python -m agents.rl.train \
  --run-dir artifacts/runs/night1 \
  --updates 20000
```

Checkpoints and `metrics.jsonl` are generated in the selected run directory. Useful health signals are smoothly declining entropy, small approximate KL, and a win rate above `0.5` against frozen snapshots.

For cloud training, use a single recent NVIDIA GPU with about 24 GB of memory, upload the repository without `artifacts/`, install CUDA JAX, run inside `tmux`, and copy the selected checkpoint back into `artifacts/runs/`. If memory is tight, pass `--num-envs 2048`.

### Simulator Limits

The JAX environment reproduces map geometry, launch and production order, fleet speed, swept collision, sun and bounds removal, rotating planets, combat, scoring, and termination. It intentionally simplifies the competition to two players, excludes comets, permits one launch per planet per turn, and discretizes send fractions, so every checkpoint must be evaluated in the real Kaggle engine.

```bash
.venv/bin/python -m agents.rl.evaluate \
  artifacts/runs/night1/ckpt_final.npz \
  --games 20
```

The evaluator alternates seats against built-in bots and the heuristic agent.
It also automatically compares the candidate against the retained historical
RL baselines in `agents/rl/checkpoints/run1/`, `run2/`, and `run3/`.

The retained baselines map to the original training runs as follows:

| Comparison run | Original run | Highest saved update |
|---|---|---|
| `run1` | `night1` | `1050` |
| `run2` | `night4` | `1000` |
| `run3` | `night5` | `1350` |

## Kaggle Submission

Create submission archives under `artifacts/submissions/`.

Heuristic agent:

```bash
mkdir -p artifacts/submissions
tar -czf artifacts/submissions/heuristic.tar.gz \
  -C agents/heuristic main.py state.py geometry.py tactics.py
```

RL agent:

```bash
cp artifacts/runs/night1/ckpt_final.npz agents/rl/weights.npz
mkdir -p artifacts/submissions
tar -czf artifacts/submissions/rl.tar.gz \
  -C agents/rl main.py features.py network.py config.py weights.npz
```

Submit with:

```bash
kaggle competitions submit orbit-wars \
  -f artifacts/submissions/heuristic.tar.gz \
  -m "heuristic agent"
```

## File Guide

Every tracked project file has one primary purpose.

| File | Purpose |
|---|---|
| `README.md` | Explains the game, both learning approaches, workflows, artifact policy, and repository layout. |
| `LICENSE` | Defines the repository's MIT license terms. |
| `requirements.txt` | Lists shared development, replay, evaluation, and RL dependencies. |
| `.gitignore` | Excludes environments, caches, generated artifacts, logs, and submission archives. |
| `agents/__init__.py` | Marks the deployable agent collection as a Python package. |
| `agents/heuristic/__init__.py` | Marks the deterministic heuristic agent as a Python package. |
| `agents/heuristic/main.py` | Exposes the Kaggle `agent(obs)` entry point and applies move legalization. |
| `agents/heuristic/state.py` | Parses observations into a game state and clamps proposed moves to legal launches. |
| `agents/heuristic/geometry.py` | Implements distance, fleet speed, and sun-intersection primitives. |
| `agents/heuristic/tactics.py` | Scores targets and generates the production-weighted expansion policy. |
| `agents/rl/__init__.py` | Marks the PPO implementation as a Python package. |
| `agents/rl/config.py` | Stores simulator, network, PPO, self-play, and run hyperparameters. |
| `agents/rl/checkpoints/run1/ckpt_01050.npz` | Retains the highest-update checkpoint from the original `night1` run for comparisons. |
| `agents/rl/checkpoints/run2/ckpt_01000.npz` | Retains the highest-update checkpoint from the original `night4` run for comparisons. |
| `agents/rl/checkpoints/run3/ckpt_01350.npz` | Retains the highest-update checkpoint from the original `night5` run for comparisons. |
| `agents/rl/env.py` | Implements the vectorizable two-player JAX game simulator. |
| `agents/rl/evaluate.py` | Evaluates a checkpoint inside the real Kaggle environment. |
| `agents/rl/features.py` | Builds observations, legality masks, and decoded launch actions for training and deployment. |
| `agents/rl/main.py` | Exposes the NumPy-only Kaggle agent and checkpoint-loading helper. |
| `agents/rl/maps.py` | Generates or loads a map bank using the real competition map generator. |
| `agents/rl/maps.npz` | Stores the reusable pre-generated training map bank. |
| `agents/rl/network.py` | Defines the framework-light policy/value network and action selection. |
| `agents/rl/train.py` | Runs vectorized PPO self-play, logging, snapshot refreshes, and checkpointing. |
| `agents/rl/weights.npz` | Stores the checkpoint currently bundled with the RL submission agent. |
| `research/__init__.py` | Marks offline research tooling as a Python package. |
| `research/evaluation/__init__.py` | Marks seeded evaluation tooling as a Python package. |
| `research/evaluation/run_match.py` | Runs one seeded real-engine match and returns stability and score summaries. |
| `research/evaluation/run_tournament.py` | Runs both seats across fixed seeds and opponents and records the aggregate verdict. |
| `research/evaluation/score.py` | Computes tournament metrics and applies the frozen keep/discard thresholds. |
| `research/evaluation/opponents/aggressive.py` | Provides a constant-pressure nearest-target league opponent. |
| `research/evaluation/opponents/idle.py` | Provides the no-action league floor. |
| `research/evaluation/opponents/nearest_planet.py` | Provides the tutorial nearest-capturable-target baseline. |
| `research/evaluation/opponents/production_greedy.py` | Provides a baseline that prioritizes production without full travel scoring. |
| `research/evaluation/opponents/production_weighted.py` | Provides the frozen geometry-aware strategy from which the heuristic agent began. |
| `research/evaluation/opponents/random_legal.py` | Provides a deterministic noisy opponent that emits legal random actions. |
| `research/evaluation/seeds/smoke.txt` | Stores the smallest fixed seed set for quick sanity checks. |
| `research/evaluation/seeds/train.txt` | Stores fixed seeds for fast heuristic iteration. |
| `research/evaluation/seeds/validation.txt` | Stores fixed seeds used by the keep/discard gate. |
| `research/evaluation/seeds/blind.txt` | Stores held-out seeds for occasional overfitting audits. |
| `research/replays/__init__.py` | Marks replay research tooling as a Python package. |
| `research/replays/download.py` | Downloads public leaderboard episodes through the Kaggle API. |
| `research/replays/parse.py` | Converts raw replay JSON into player-turn and action CSV tables. |
| `research/replays/analyze.py` | Enriches replay actions with inferred tactical features and episode summaries. |
| `tests/test_heuristic.py` | Tests heuristic geometry, speed bounds, and emitted-move legality. |
| `tests/test_rl_env.py` | Pins simulator physics, combat, reward, feature, and action-decoding behavior. |

## Artifact Policy

`artifacts/` is intentionally absent from Git and may contain:

```text
artifacts/
  evaluation/results.tsv
  replays/raw/*.json
  replays/tables/*.csv
  runs/<run-name>/*
  submissions/*.tar.gz
```

Keep the selected deployable `agents/rl/weights.npz`, reusable
`agents/rl/maps.npz`, and the three curated comparison checkpoints in source
control; full checkpoint histories and downloaded datasets should live in
external storage when they need to be preserved.
