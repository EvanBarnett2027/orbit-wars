# Orbit Wars -- Heuristic Learning Workspace

Auto-research / heuristic learning setup for the Kaggle Orbit Wars
competition. The submitted agent is a hand-written deterministic
policy; an evaluation harness + replay analyzer + hard-case suite
drives an autonomous loop that edits the policy and keeps only changes
that survive validation.

## Layout

| Path | What lives here | Bundled to Kaggle? |
|------|-----------------|--------------------|
| `agent/` | The submitted policy (main, policy, state, geometry, tactics). | **Yes** |
| `context/` | Game rules, getting-started guide, simple example agent. | No |
| `replays/` | Raw replay JSON + parsed CSV tables + parser script. | No |
| `research/` | Match runner, tournament harness, replay analyzer, ledger, memory. | No |
| `tests/` | pytest unit / legality / hard-case tests. | No |
| `docs/instructions.tex` | Ordered setup checklist for this whole project. | No |
| `docs/auto_research.tex` | Background design doc (the "why"). | No |
| `options.md` | Earlier brainstorm of policy options. | No |

Read `docs/instructions.tex` (or its PDF) for the step-by-step setup.
Read `docs/auto_research.tex` for the reasoning behind the design.

## Quick start

```bash
# 1. Verify the env imports
.venv/bin/python -c "from kaggle_environments import make; print(make('orbit_wars'))"

# 2. Play the candidate against a random opponent
.venv/bin/python -c "
from kaggle_environments import make
env = make('orbit_wars', configuration={'seed': 42}, debug=True)
env.run(['agent/main.py', 'random'])
print([(i, s.reward) for i, s in enumerate(env.steps[-1])])
"

# 3. Re-parse the replay tables
.venv/bin/python replays/tools/parse_replays.py

# 4. Then follow docs/instructions.tex from Step 1.
```
