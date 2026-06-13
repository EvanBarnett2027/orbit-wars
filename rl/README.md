# Reinforcement Learning for Orbit Wars

This directory contains a complete, self-contained RL training setup for the
Orbit Wars Kaggle competition. It trains a neural-network policy with **PPO
self-play** inside a **JAX re-implementation of the game** that runs thousands
of games in parallel on a single GPU, then exports the trained network as a
NumPy-only agent you can submit to Kaggle.

This README is both the design plan and a primer — it assumes you have not
done RL before.

---

## 1. RL in 60 seconds (in terms of this game)

In the heuristic approach (what `agent/` does today), *you* write the rules:
"send `garrison + 1` ships to the nearest planet". In RL, you instead define:

- **Observation** — what the agent sees each turn (planets, ships, fleets).
- **Action** — what it may do each turn (launch fleets).
- **Reward** — a number telling it how well it is doing (did it win? is its
  ship count growing faster than the opponent's?).

Then an algorithm plays the game *millions of times*, nudging the network's
weights so that actions which led to high reward become more probable, and
actions which led to low reward become less probable. Nobody writes strategy
rules; strategy emerges from trial and error.

The algorithm used here is **PPO (Proximal Policy Optimization)** — the
de-facto standard. The loop is:

```
repeat:
  1. ROLLOUT: play N steps of the game in many parallel games, using the
     current network. Record (observation, action, reward) at every step.
  2. ADVANTAGE: for each recorded action, estimate "was this action better
     or worse than what the network usually does here?" (using a learned
     value function — a second output of the same network that predicts
     "how good is this position?").
  3. UPDATE: gradient-descent the network to make better-than-average
     actions more likely — but only a *small* step ("proximal"), which is
     what keeps training stable.
```

Two PPO terms you'll see in the logs:
- **value loss** — how wrong the position-evaluation head is.
- **entropy** — how random the policy still is. It starts high (random play)
  and should fall as the policy commits to a strategy. If it crashes to ~0
  early, the policy collapsed onto one behavior too soon.

**Self-play:** Orbit Wars is two-player and zero-sum, so who is the opponent?
The agent plays *itself* (plus a few frozen older copies of itself, so it
can't just overfit to its current mirror). This is the AlphaZero/OpenAI-Five
recipe: the opponent gets stronger exactly as fast as the agent does.

---

## 2. Why a JAX simulator (the key engineering decision)

PPO is sample-hungry: think 50–300 **million** game steps for a game of this
complexity. The real Kaggle engine (`kaggle_environments`) is pure Python and
simulates roughly a few hundred steps/second on one CPU core — that would be
*months* of compute.

**JAX** is a NumPy-like library from Google that compiles array code to run
on GPUs, and can *vectorize* a function over a batch dimension (`vmap`). So
instead of one Python game loop, we rewrite the game's physics as array math
(all planets at once, all fleets at once), then `vmap` it over **4096
simultaneous games** and `jit`-compile the whole thing — environment *and*
neural network — into one GPU program. This is the "PureJaxRL / Brax"
pattern, and it reaches **millions of steps/second** on a single GPU. An
overnight run gives a few hundred million steps — exactly the budget PPO needs.

The cost: we must re-implement the game faithfully (`rl/env.py`), and any
difference between our simulator and the real engine is a "sim-to-real gap"
the policy might exploit or trip over. Section 6 covers what's replicated
exactly, what's simplified, and how we verify.

---

## 3. Design

### 3.1 Observation (what the network sees) — `features.py`

The board has a variable number of planets (20–40), so we use a fixed array
of `N = 40` planet slots with an `exists` mask. Each planet slot gets ~17
features: ownership (mine/enemy/neutral), position (centered, normalized),
orbit radius and an "is orbiting" flag, ships (log-scaled), production,
radius, and — instead of feeding raw fleets to the network — **incoming fleet
aggregates**: friendly and enemy ships currently en route to that planet,
bucketed by arrival time (≤6 / ≤16 / ≤40 turns). This turns the messy
variable-length fleet list into per-planet "threat/support" numbers, which is
both simpler and closer to what actually matters tactically.

A small global feature vector (game progress, total ship/production ratios,
rotation speed) is appended at the pooling stage.

**Symmetry trick:** player 1's home is the 180°-rotation of player 0's
(the map generator guarantees this). We *canonicalize*: when acting as
player 1, rotate the whole board 180° so every observation looks like "I am
player 0 in the bottom-left frame". One network then plays both seats, all
data is shared, and the network never wastes capacity learning two mirrored
strategies.

### 3.2 Action space (the hard part of RTS RL)

The raw action space — any number of `[planet, angle, ships]` launches with a
*continuous* angle — is intractable to explore: a random continuous angle
almost never hits anything. We factor it into something small and discrete
that can still express nearly every useful move:

> **For each planet you own, each turn: pick a *target planet* (or "hold"),
> and a *send fraction* — 25%, 50%, or 100% of the garrison.**

The decoder (`features.py`) turns `(target, fraction)` into the raw
`[planet_id, angle, ships]` move, doing the aiming *for* the network:
- it solves the **intercept problem** for orbiting targets (aim where the
  planet *will* be, iterating aim → travel-time → new aim a few times);
- it **masks out** targets whose flight path would cross the sun, and masks
  everything except "hold" for planets you don't own.

Masking matters: the network never wastes exploration on illegal or
guaranteed-suicidal moves. This single design choice is worth more than most
hyperparameter tuning.

### 3.3 Network — `network.py`

A small permutation-aware encoder (~250k parameters, pure JAX, no framework):

```
per-planet MLP encoder (17 → 96 → 96)            "what is each planet?"
        │
mean+max pool over planets + global features      "what is the board state?"
        → context vector c (192)
        │
3 heads:
  target head:  pointer-style attention — each owned planet's embedding
                queries all planet embeddings → logits over 40 targets + hold
  fraction head: logits over {25%, 50%, 100%} per planet
  value head:   MLP(c) → scalar "how good is this position for me?"
```

A pointer/attention head (score = query·key) is the standard way to "select
one of the entities you see" — it works for any planet count and is
permutation-consistent.

### 3.4 Reward

Win/loss alone (+1/−1 after 500 turns) is too sparse to learn from. We add
**shaped reward**: each step, the change in `(my total ships − opponent total
ships) / 300`. Because it's a *difference of a running score*, it telescopes
— summed over the game it equals the final ship advantage, so it doesn't
distort the objective ("potential-based shaping"), it just delivers the
signal early. Terminal bonus: ±1 for win/loss. The shaping directly mirrors
the actual Kaggle scoring rule (most total ships wins).

### 3.5 Training loop — `train.py`

PureJaxRL-style PPO, entirely jit-compiled:

- 4096 parallel games; both seats played by the current network
  (canonicalized), so every game yields *two* trajectory streams.
- Opponent pool: games are split into 4 groups — group 0 plays the live
  network (pure self-play); groups 1–3 play frozen snapshots that are
  refreshed round-robin every ~50 updates. This prevents the classic
  self-play pathology of strategy cycling (rock → paper → scissors → rock).
  Only the live seats' data is used for learning.
- Rollout 128 steps → GAE(γ=0.995, λ=0.95) → 4 PPO epochs, 8 minibatches.
- Checkpoints (`.npz`) + `metrics.jsonl` every 25 updates.

### 3.6 Deployment back to Kaggle

Kaggle runs your agent in a sandbox (1 s/turn, no GPU, no JAX). The exported
checkpoint is a plain dict of NumPy arrays, and `kaggle_agent.py`
re-implements the forward pass in ~30 lines of NumPy (a few matmuls —
microseconds per turn). Featurization/decoding code is *shared* between
training and deployment (`features.py` is written against a NumPy-compatible
API), so there is no train/deploy skew in the parts that are easy to get
subtly wrong.

---

## 4. File map

| File | What it is |
|---|---|
| `README.md` | This plan/explainer. |
| `AWS_SETUP.md` | **How to run training on AWS GPUs overnight.** |
| `requirements.txt` | Python deps (JAX, optax, numpy). |
| `config.py` | Every hyperparameter, in one dataclass. |
| `maps.py` | Builds `maps.npz`: a bank of 4096 boards generated by the *real* Kaggle map generator, so training maps match the competition distribution exactly. |
| `env.py` | The JAX game engine: launch → production → movement w/ swept collision → rotation → combat → scoring. `reset`/`step`, fully vectorizable. |
| `features.py` | Observation builder + action decoder + legality/sun masks. Works with both `jax.numpy` (training) and `numpy` (deployment). |
| `network.py` | Policy/value network: init, forward, sampling. Pure JAX param dicts → trivially exportable. |
| `train.py` | PPO self-play training. `--smoke` runs a 2-minute CPU check. |
| `evaluate.py` | Sim-to-real check: plays a checkpoint inside the **real** `kaggle_environments` engine vs. the repo's heuristic agent and built-in bots. |
| `kaggle_agent.py` | NumPy-only submission agent (`agent(obs)`), loads `weights.npz`. |
| `test_env.py` | Pytest suite pinning the JAX engine to the reference engine's semantics. |

## 5. Workflow

```bash
# 0. once, locally — verify everything works on CPU (~2 min)
.venv/bin/python -m pip install -r rl/requirements.txt   # already satisfied locally
.venv/bin/python -m pytest rl/test_env.py -q
.venv/bin/python -m rl.train --smoke

# 1. on AWS (see AWS_SETUP.md) — train overnight
python -m rl.train --run-dir runs/overnight1

# 2. back home — copy runs/ down, then sanity-check in the REAL engine
.venv/bin/python -m rl.evaluate runs/overnight1/ckpt_final.npz --games 20

# 3. bundle for Kaggle
cd rl
cp ../runs/overnight1/ckpt_final.npz weights.npz
tar -czf ../submission_rl.tar.gz main.py kaggle_agent.py features.py \
    network.py config.py weights.npz
```

(`evaluate.py` prints win rates vs. the built-in `starter`/`random` bots and
vs. your current heuristic `agent/main.py` — only submit if it beats them.)

## 6. Fidelity: what the JAX sim replicates vs. simplifies

Replicated **exactly** (same formulas/order as `orbit_wars.py`):
maps from the real generator; turn order (launch → production → move →
rotate → combat); fleet speed `1+(6−1)·(ln s/ln 1000)^1.5`; swept-pair
continuous collision (moving fleet vs. moving planet); sun/bounds removal;
combat resolution incl. tie-annihilation and the `< 0` capture rule;
rotation `θ₀ + ω·t` for planets with `orbit_r + radius < 50`; scoring and
termination (step 498, elimination).

Simplified (documented sim-to-real gaps):
- **No comets.** They're a minor mechanic (production 1, low ships, on board
  ≤40 turns). The deployed agent simply never targets comets; the opponent
  may harvest a few extra ships. Adding comets to the JAX env is the top
  follow-up if eval shows it matters.
- **One launch per planet per turn** (the engine allows several). Rarely
  binding — you can split a garrison over consecutive turns.
- **Fixed send fractions** (25/50/100%) instead of arbitrary integers.
- 2-player only (matches the competition's episodes).

`test_env.py` pins the replicated parts; `evaluate.py` measures whatever gap
remains where it counts — win rate in the real engine.

## 7. What "good" looks like overnight

On a single L4/A10G expect a few hundred thousand env-steps/sec after the
first (slow, compiling) update — hundreds of millions to ~1B steps
overnight, well past the budget where PPO self-play produces non-trivial
play. Watch `metrics.jsonl`:
- `winrate_vs_snapshots` sitting above 0.5 → the agent beats its frozen
  past selves → it is genuinely improving (the cleanest self-play signal);
- `entropy` declining smoothly, not collapsing in the first hour;
- then confirm with `evaluate.py` win rate in the real engine.
