# tests/

All tests run with `pytest tests/` from the repo root. Three layers:

| File | Layer | Purpose |
|------|-------|---------|
| `test_geometry.py` | Unit | Fleet speed, sun intersection, orbit/comet prediction, intercept. |
| `test_policy_legality.py` | Property | Generated moves use owned planets, positive ints, no over-launch. |
| `test_hard_cases.py` | Regression | Replays a saved obs through `agent.policy.agent` and checks envelopes from `hard_cases.jsonl`. |
| `hard_cases.jsonl` | Data | One JSON object per line. See `research/make_cases.py` for the schema. |

`test_hard_cases.py` is the load-bearing one. It is what stops the
auto-research loop from "fixing" one thing while quietly breaking
another. New cases are added every time we lose a game we should not
have, or every time we manually correct a bad behavior.

Tournament smoke tests (run a handful of seeds vs. simple opponents
after every edit) live in `research/run_tournament.py`, not here --
they take too long for a pytest run.
