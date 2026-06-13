# Prompt: Heuristic Learning Loop for the Orbit Wars Agent

Copy everything in the fenced block below into a **new Claude Code session** started
from the repo root. It runs the replay-guided "Heuristic Learning" loop that improves
`agents/heuristic/` until it beats the scripted league and closes the gap to the RL
agent.

---

```text
ROLE
You are improving the deterministic heuristic Orbit Wars agent in this repo through
repeated, test-gated code edits — the "Heuristic Learning" loop (the learned object
is the agent's source code, not neural weights; cf. trinkle23897.github.io/
learning-beyond-gradients). Work autonomously, one hypothesis at a time, keeping only
changes that pass a frozen evaluation gate.

GOAL
Raise the heuristic's strength in the REAL Kaggle engine until it:
  1. beats every scripted league opponent (production_weighted, aggressive,
     nearest_planet, production_greedy, random_legal) with win rate > 0.5, and
  2. measurably narrows the gap to the RL agent (agents/rl/main.py), which currently
     beats the heuristic 20-0.
Stop when you can no longer find a change that passes the gate after several honest
attempts, or when goal (1) is met and the RL win rate against the heuristic has
dropped meaningfully below 1.00.

REPO MAP (only edit the first group)
  agents/heuristic/main.py      Kaggle entry point + move legalization
  agents/heuristic/state.py     obs parsing + clamps moves to legal launches
  agents/heuristic/tactics.py   target scoring + production-weighted expansion (the policy)
  agents/heuristic/geometry.py  distance / fleet_speed / sun-intersection
DO NOT edit (these define the gate and the opponents — editing them invalidates results):
  research/evaluation/score.py            (frozen keep/discard thresholds)
  research/evaluation/opponents/*.py      (the league)
  research/evaluation/seeds/validation.txt and blind.txt (frozen seed sets)
  agents/rl/*                              (the RL agent and its weights)

ENV / COMMANDS (this machine; venv at .venv)
  Tests (must stay green):
    .venv/bin/python -m pytest -q
  Single match (real engine), any two agent files:
    .venv/bin/python -m research.evaluation.run_match \
      --agent-a agents/heuristic/main.py \
      --agent-b research/evaluation/opponents/production_weighted.py --seed 42
  Smoke tournament (fast sanity, ~84 matches):
    .venv/bin/python -m research.evaluation.run_tournament \
      --candidate agents/heuristic/main.py --seeds smoke \
      --opponents random,league --status smoke --note "<what changed>"
  Validation gate (the real keep/discard, ~200 matches — slower):
    .venv/bin/python -m research.evaluation.run_tournament \
      --candidate agents/heuristic/main.py --seeds validation \
      --opponents random,league --note "<what changed>"
  Direct heuristic-vs-RL check (progress toward goal 2):
    .venv/bin/python -m research.evaluation.run_match \
      --agent-a agents/heuristic/main.py --agent-b agents/rl/main.py --seed 1000
  Optional replay mining (only if Kaggle API creds + a prior submission exist; skip if not):
    .venv/bin/python -m research.replays.download
    .venv/bin/python -m research.replays.parse
    .venv/bin/python -m research.replays.analyze
  Tournament rows append to artifacts/evaluation/results.tsv (gitignored).

THE GATE (research/evaluation/score.py — do not change it, just satisfy it)
  DISCARD if illegal_actions or timeouts increase vs the prior kept row.
  KEEP    if mean_reward improves by >= 0.05, OR score_diff improves by >= 1000 with
          mean_reward not regressing > 0.05.
  mean_reward in [-1,1] is the trustworthy primary signal. NOTE: the engine-derived
  score_diff (ship margin) is unreliable when a player is eliminated (it can read 0
  for a clear win), so trust WIN RATE / mean_reward over score_diff, and use
  per-opponent records to diagnose.

LOOP (repeat)
  1. Establish/confirm the baseline: run the smoke tournament and a couple of single
     matches vs production_weighted and aggressive; read the actual moves to see HOW
     the heuristic loses (does it expand too slowly? leave planets over-garrisoned?
     never attack enemies? drop launches in legalization? aim badly at orbiting
     targets?). If replay mining is available, use it; otherwise diagnose from match
     play and the code.
  2. Form ONE concrete hypothesis (single variable), e.g. "garrison reserve is too
     large, so available ships are usually 0" or "TRAVEL_TIME_WEIGHT over-penalizes
     distant high-production targets". Write it down.
  3. Make the smallest edit to agents/heuristic/* that tests it. Keep the agent
     DETERMINISTIC and within the 1-second/turn budget (no search blowups).
  4. Gate it:
       a. .venv/bin/python -m pytest -q   (must pass; fix or revert if not)
       b. smoke tournament (catch crashes / illegal actions / obvious regressions)
       c. validation tournament (the real keep/discard verdict)
     Keep the change ONLY if pytest is green AND the validation run is a "keep".
     Otherwise revert it fully and try a different hypothesis.
  5. After each kept change, also run the heuristic-vs-RL match set (seeds 1000-1004,
     both seats) and record the heuristic's win rate vs RL.
  6. Log each iteration in a markdown ledger you create at
     artifacts/heuristic_loop/ledger.md: hypothesis, edit summary (files/lines),
     pytest result, smoke result, validation verdict + reason, per-opponent win
     rates, and heuristic-vs-RL win rate. One row per attempt (kept or discarded).

GUARDRAILS
  - One hypothesis and one logical change per gate run; never bundle several edits.
  - Never edit the gate, the opponents, the frozen seed sets, or the RL agent.
  - Never tune against the `blind` seeds; use them at most ONCE at the very end as an
    overfitting audit, and report the result without further editing afterward.
  - Preserve determinism and the 1s turn budget; if a change risks a timeout, reject it.
  - If pytest needs new coverage for behavior you changed, add focused tests in
    tests/test_heuristic.py.

DELIVERABLE (final message)
  - A short before/after table: per-opponent win rate (baseline vs final) on the
    validation seeds, plus heuristic-vs-RL win rate before/after.
  - The list of kept changes (with one-line rationale each) and the discarded
    hypotheses.
  - The blind-seed audit number.
  - Two-or-three sentences I can paste into a slide: what the loop changed, how much
    the heuristic improved, and whether it closed the gap to the RL agent.
  - Leave artifacts/heuristic_loop/ledger.md complete so the run is reproducible.

Start by confirming the baseline (step 1) and printing your first hypothesis before
editing anything.
```

---

## Notes for you (not part of the prompt)

- The loop is **autonomous and gated** — it only keeps changes that pass `pytest` +
  the frozen validation tournament, so it can't silently overfit or break the agent.
- Each validation tournament is ~200 real-engine matches (a few minutes on CPU), so a
  full session of several iterations can take a while; that's expected.
- **Replay mining is optional.** `research.replays.download` needs Kaggle API
  credentials and at least one prior submission. If those aren't set up, the prompt
  tells the session to diagnose from match play instead — it will still work.
- When the loop finishes, the new per-opponent and heuristic-vs-RL numbers can drop
  straight into the two results slides (`Results: The Heuristic Baseline` and the RL
  bar chart) in `slides/main.tex`, replacing the current baseline figures.
