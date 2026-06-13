# Orbit Wars Agent Options

This file outlines possible agent models for the Orbit Wars Kaggle competition.
The current `main.py` is a nearest-target baseline: it sends just enough ships
from each owned planet to capture the closest planet not owned by the player.
That is a useful starting point, but it leaves a lot of value on the table:
production rate, travel time, rotating planets, enemy fleets, sun collisions,
and late-game scoring all matter.

## Competition Constraints That Shape The Model

- The agent must expose `agent(obs)` and return moves as
  `[from_planet_id, angle_in_radians, num_ships]`.
- Each turn is time-limited, so expensive search should be tightly bounded.
- The board is continuous 2D space with a sun at `(50, 50)` that destroys fleets.
- Fleet speed increases with fleet size, so larger attacks arrive faster and can
  change the value of targets.
- Inner planets rotate, which makes naive `atan2(current_target - source)` aim
  inaccurate for longer shots.
- Final score counts ships on planets plus ships in fleets, so late-game moves
  should avoid wasting ships on attacks that cannot land in time.

## Option 1: Production-Weighted Greedy Expansion

Upgrade the baseline by scoring targets instead of choosing the nearest one.
For each owned planet, evaluate every neutral or enemy planet with a value such as:

```text
score = production_value - capture_cost - travel_time_penalty - risk_penalty
```

Useful features:

- Target production, because high-production planets compound over the game.
- Target garrison, because ships spent capturing are temporarily removed from
  defense and scoring.
- Distance and expected travel time.
- Whether the shot path intersects the sun.
- Whether the target is neutral or enemy-owned.

Why it is attractive:

- Easy to implement on top of the current `main.py`.
- Usually much stronger than nearest-only expansion.
- Fast enough to run every turn with no special optimization.

Main risk:

- Still myopic. It may over-expand, ignore incoming attacks, or lose planets
  shortly after capturing them.

## Option 2: Predictive Aiming Agent

Keep a heuristic target scorer, but replace current-position aiming with
intercept aiming. For static planets, the current `atan2` angle works. For
orbiting planets and comets, estimate where the target will be when the fleet
arrives, then aim at that future position.

Implementation idea:

1. Estimate fleet speed from the number of ships being sent.
2. Estimate travel turns from source-to-target distance divided by fleet speed.
3. Predict the target position at that future turn using `angular_velocity`,
   `initial_planets`, and comet path data when available.
4. Recompute angle toward the predicted point.
5. Iterate the estimate a few times because target position affects distance.

Why it is attractive:

- Directly addresses one of the game-specific mechanics.
- Can be layered onto any heuristic strategy.
- Makes long-range attacks and comet captures much more reliable.

Main risk:

- Requires careful geometry. A slightly wrong prediction can send fleets past
  the target or into the sun.

## Option 3: Fleet-Aware Defense And Reinforcement

Add a defensive model that predicts incoming fleet impacts and reserves ships
before launching attacks. The agent should classify each owned planet as safe,
threatened, or doomed based on visible enemy fleets.

Possible behavior:

- Estimate which planet each enemy fleet is likely to collide with.
- Predict arrival time and attacking ship count.
- Keep enough ships on threatened planets to survive.
- Send reinforcements from nearby friendly planets if they can arrive in time.
- Avoid launching from planets that are likely to be attacked soon.

Why it is attractive:

- Prevents the common greedy-agent failure mode of emptying planets.
- Turns ship count into staying power instead of constant overextension.
- Supports stronger mid-game play once borders form.

Main risk:

- Predicting fleet collisions is more complex than direct planet targeting,
  especially with rotating planets and swept collisions.

## Option 4: Phase-Based Rule Agent

Use a finite-state strategy that changes priorities across the 500-turn game.

Suggested phases:

- Early game: aggressively capture nearby high-production neutral planets.
- Mid game: balance expansion, defense, and enemy pressure.
- Comet windows: prioritize cheap comet captures when they are reachable and
  will stay on the board long enough to produce value.
- Late game: favor preserving total ships and launching attacks only when they
  can land before turn 500.

Why it is attractive:

- Matches the scoring and spawn schedule better than a single greedy rule.
- Easy to debug because each decision has a clear tactical reason.
- Works well as a wrapper around Options 1, 2, and 3.

Main risk:

- Hand-tuned thresholds may overfit local tests unless evaluated across many
  random seeds and opponent types.

## Option 5: Opportunity Strike Agent

Track enemy planets and look for efficient attacks, especially recently captured
or under-defended high-production planets. Instead of treating all non-owned
planets equally, the agent distinguishes between neutral expansion and offensive
pressure.

Possible scoring additions:

- Enemy production denied.
- Enemy garrison weakness.
- Distance from our nearest strong planet.
- Whether multiple friendly planets can coordinate a same-turn attack.
- Whether another opponent may capture the target first.

Why it is attractive:

- Scores better against passive or greedy opponents.
- Can punish enemies that spend too many ships expanding.
- Encourages coordinated attacks rather than isolated small fleets.

Main risk:

- Over-attacking enemy planets can waste ships if neutral expansion remains
  available and safer.

## Option 6: Bounded Rollout Or Beam Search

Generate a small set of candidate moves each turn, simulate a simplified future
for several turns, and choose the move set with the best projected score.

Candidate actions could include:

- Do nothing.
- Capture best neutral target.
- Attack best enemy target.
- Reinforce most threatened planet.
- Split a strong planet between two targets.

The simulator does not need to perfectly match the environment at first. Even a
rough model of production, travel time, and ownership changes can improve
decision quality.

Why it is attractive:

- Looks beyond immediate capture cost.
- Can compare attack versus defense in a unified score.
- Useful for tuning thresholds in simpler agents.

Main risk:

- Full physics and multi-agent forecasting may be too expensive or brittle under
  the action timeout. Keep the branching factor small.

## Option 7: Monte Carlo Strategy Selector

Instead of searching exact moves, maintain several strategy policies and use
randomized rollouts or seed-based local tournaments to choose which policy to
use. Example policies:

- Expansion-heavy.
- Defense-heavy.
- High-production greedy.
- Enemy pressure.
- Comet-focused.

At runtime, the agent can select a policy based on map features such as number
of neutral planets, average distance, production distribution, and current score
margin.

Why it is attractive:

- Easier than learning a full action policy.
- Makes the agent adaptable across map layouts.
- Can be developed offline by testing many seeds.

Main risk:

- Runtime rollouts may be too slow. The safer version is offline tuning, with
  the final strategy selector encoded as simple rules.

## Option 8: Offline Learned Heuristic Weights

Build a hand-designed feature model, then tune the weights offline through self
play or local tournaments. The submitted `main.py` would still be deterministic
and lightweight, but its constants would be learned rather than guessed.

Feature examples:

- Target production.
- Target garrison.
- Distance and travel time.
- Ownership type: neutral, enemy, friendly.
- Source surplus after launch.
- Incoming enemy pressure.
- Remaining turns.
- Sun-path risk.

Training approaches:

- Random search over weights.
- Evolutionary optimization.
- Bayesian optimization if available locally.
- Self-play tournaments over fixed seed batches.

Why it is attractive:

- Keeps the final submission simple and robust.
- Helps avoid endless manual threshold tweaking.
- Can optimize directly against local win rate.

Main risk:

- Needs a reliable local evaluation harness and enough seeds to avoid overfitting.

## Option 9: Full Reinforcement Learning Policy

Train a policy model from self-play that maps observations to actions. This is
the most ambitious option and probably not the best first implementation, but it
could be explored if the competition becomes serious enough.

Possible representation:

- Planet-level graph features, with each planet as a node.
- Fleet-level features summarized by owner and predicted target.
- Action head that chooses source planet, target planet, and ship fraction.
- Geometry layer that converts target choice into an angle.

Why it is attractive:

- Could discover non-obvious tactics.
- Naturally handles complex tradeoffs if trained well.

Main risk:

- Large engineering cost.
- Hard action space because moves are continuous angles plus ship counts.
- Hard to train under limited data and time.
- Final Kaggle submission may need to bundle model weights, increasing
  complexity.

## Using Leaderboard Replay Data

The `games/` folder can become a useful source of expert demonstrations. The
sample replay `games/episode-76408998.json` contains a full game between
`bowwowforeach` and `Vadasz`, with observations and submitted actions for both
agents at every recorded step. In that example, `bowwowforeach` won by
elimination after 97 recorded steps.

Concrete findings from `episode-76408998.json`:

- The game ended early by elimination, not by the 500-turn score limit. That
  suggests strong agents may push decisive mid-game attacks rather than only
  optimizing final ship count.
- The winner launched much more material: 115 moves and 5,501 ships, compared
  with 73 moves and 2,330 ships for the losing player.
- The winner was more active across the whole short game: 31 action turns before
  step 50 and 33 action turns after step 50.
- Production lead mattered quickly. By step 50, the winner had 13 planets and
  55 production; the opponent had 6 planets and 24 production.
- Multi-launch turns are common in strong play. The winner launched multiple
  fleets on 28 turns and reached as many as 6 moves in one turn.
- Comets mattered immediately after spawning at step 50. By step 60, the winner
  controlled 3 of the 4 active comets in this replay.
- The first neutral captures heavily favored useful production: early captures
  included production-4 and production-5 planets rather than only the nearest
  low-value planets.

These are only one-game findings, so they should guide hypotheses rather than
be treated as universal truths. Once we collect more replays, we can look for
patterns that survive across maps, seeds, and opponents.

### Data Idea 1: Replay Parser And Feature Table

Build a small parser that converts replay JSON files into a table with one row
per player-turn and optional rows per action.

Useful fields:

- Step, player, reward, and eventual winner.
- Owned planet count, total production, planet ships, fleet ships, and neutral
  planet count.
- Action count, ships launched, source planet, launch angle, and source state.
- Comet IDs, comet ownership, and turns since comet spawn.
- Ownership changes between consecutive observations.

Why it helps:

- Gives us quick aggregate comparisons between our agents and top replays.
- Makes it easy to track whether our agent is too passive, over-expanding, or
  missing comet opportunities.
- Creates training data for imitation or heuristic tuning.

### Data Idea 2: Learn Target-Scoring Weights From Expert Actions

For every expert action, infer the likely target by ray-casting the launch angle
against planets or by matching the fleet's eventual collision in later steps.
Then compare the chosen target with all legal alternatives from that source
planet.

Potential labels:

- Chosen target planet.
- Chosen ship count.
- Whether the action captured, reinforced, or attacked.
- Travel time and final outcome.

Model options:

- Train a simple ranking model over candidate targets.
- Fit heuristic weights for production, distance, garrison, enemy ownership,
  comet status, and sun-path risk.
- Use pairwise comparisons: chosen target should score higher than unchosen
  legal targets.

Why it helps:

- Directly improves Option 1 without needing a full RL system.
- Gives principled constants for the baseline scoring formula.
- Helps discover whether top agents value production, position, or aggression
  differently across phases.

### Data Idea 3: Ship-Count Calibration

Use replays to study how many ships strong agents send from each source state.
Instead of only sending `target.ships + 1`, learn common ship-sizing patterns.

Questions to answer:

- Do top agents over-send to increase fleet speed?
- How many ships do they leave behind on source planets?
- Do they send different fractions during expansion, attacks, and comet races?
- Are large fleets used mostly for speed, combat certainty, or finishing blows?

Why it helps:

- Fleet speed scales with ship count, so exact ship sizing is strategic.
- Our baseline may be too conservative if it sends just enough ships and arrives
  late.
- Good ship sizing can improve both capture reliability and tempo.

### Data Idea 4: Opening Book By Map Features

The first 20-40 turns are especially valuable because map symmetry and neutral
planet positions strongly shape the game. We can cluster openings by map
features and record expert first captures.

Useful map features:

- Home planet position.
- Nearby high-production neutral planets.
- Static versus orbiting planet layout.
- Sun-blocked routes.
- Starting garrisons around the home quadrant.

Why it helps:

- Strong early expansion compounds through production.
- A lightweight opening table can outperform generic heuristics on common map
  patterns.
- The fallback can still be Option 1 when no known opening pattern matches.

### Data Idea 5: Comet Timing Policy

Because comets spawn at known steps, replays can show when strong agents start
preparing for them and how much they value temporary production.

Signals to extract:

- Which comet IDs were captured first.
- Launches from or toward comets.
- Whether agents use comets as production sources, launch pads, or distractions.
- How often ships are lost when comets leave the board.

Why it helps:

- The baseline currently treats comets like normal planets.
- Replay data can tell us when comets are worth contesting and when they are too
  temporary to justify the ships.

### Data Idea 6: Opponent Pressure And Kill Patterns

Track ownership flips and attacking fleet arrivals to find how strong agents
turn production leads into eliminations.

Patterns to mine:

- Repeated attacks on the same contested high-production planet.
- Coordinated multi-source attacks.
- Timing attacks after the opponent empties a planet.
- Finishing moves that target the opponent's last production sources.

Why it helps:

- Supports Option 5 by identifying when offense beats neutral expansion.
- Helps build an endgame mode focused on eliminating the opponent before they
  can recover.
- Gives concrete tests for whether our agent is too passive after taking a lead.

### Data Idea 7: Benchmark Against Expert Replay Metrics

Use replay-derived metrics as diagnostics for local agents, even before trying
to imitate decisions exactly.

Example metrics:

- Production by steps 25, 50, and 75.
- Neutral captures by production tier.
- Moves per 50 turns.
- Multi-launch turns.
- Ships launched per owned planet.
- Comet ownership by 10 turns after spawn.
- Number of enemy planet captures before step 100.

Why it helps:

- Faster feedback than only looking at win/loss.
- Makes regressions visible when a new strategy becomes too slow or too timid.
- Lets us compare our baseline against top-player tempo.

## Recommended Development Path

1. Build Option 1 first: production-weighted greedy expansion.
2. Add Option 2: predictive aiming and sun-path filtering.
3. Add Option 3: incoming-fleet defense and launch reserves.
4. Wrap with Option 4: phase-specific priorities.
5. Use Option 8 to tune heuristic weights after a local evaluation harness exists.

This path keeps the agent understandable while steadily adding game-specific
strength. The best near-term target is not a large ML model. It is a fast,
geometry-aware heuristic agent that captures valuable planets, avoids bad shots,
and does not empty planets that are about to be attacked.
