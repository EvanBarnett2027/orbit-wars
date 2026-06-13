# research/opponents/

Hand-coded reference agents that make up the tournament league. Each
file is a self-contained Kaggle agent: a top-level `agent(obs)`
function plus its helpers, with no imports from `agent/` or
`research/`. The auto-research loop never edits these.

| File | Strategy | Why it's in the league |
|------|----------|------------------------|
| `idle.py` | Returns `[]` every turn. | League floor. Tying or losing here is a bright-line bug. |
| `nearest_planet.py` | Closest unowned planet we can afford to capture. | Tutorial-level baseline (was `context/example.py`). |
| `production_greedy.py` | Highest-production planet we can afford. | Pure tunnel vision on production -- isolates the value of distance/travel-time scoring. |
| `production_weighted.py` | Score every target by production / cost / travel time / distance / sun-path; one attack per source per turn; reserves a small garrison. | The strategy `agent/policy.py` was ported from in Step 3. Acts as a frozen reference of "where we started" once `agent/` begins to diverge. |
| `aggressive.py` | Every owned planet launches 80% of its ships at the nearest non-owned target. | Constant fleet pressure. Stress test for defense and reinforcement. |
| `random_legal.py` | One random legal move per turn (seeded by step + planet IDs). | Noisy non-greedy stressor. Deterministic across reruns. |

The only opponent that lives outside this directory is `random` --
the `kaggle_environments` built-in -- which is non-deterministic and is
the dominant source of run-to-run noise in `results.tsv`.

## Calling the league

`run_tournament.py` recognizes `league` as a shorthand that expands to
every `*.py` file in this directory. Canonical opponent pool:

```
--opponents random,league
```

To smoke a single new opponent:

```
.venv/bin/python research/run_match.py \
    --agent-a agent/main.py \
    --agent-b research/opponents/aggressive.py \
    --seed 1
```

## Adding a new opponent

1. Create `your_strategy.py` with `agent(obs)` at module level.
2. Standard library only (importing from `kaggle_environments` is
   acceptable but discouraged -- keep these self-contained).
3. Stay within the per-turn action timeout.
4. If your agent uses randomness, derive the seed from the observation
   (see `random_legal.py`) so `results.tsv` stays reproducible.
5. Run a smoke match before relying on it.
