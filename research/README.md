# research/

Everything used to discover, evaluate, and protect changes to the
submitted policy. **None of this is bundled into the Kaggle submission.**

| Path | Purpose |
|------|---------|
| `run_match.py` | Run one seeded match between two agents. |
| `run_tournament.py` | Run a fixed seed/opponent batch; the keep/discard gate. |
| `analyze_replays.py` | Extend replays/replay_tables with policy-relevant columns. |
| `make_cases.py` | Turn replay snippets into hard cases in `tests/hard_cases.jsonl`. |
| `score.py` | Shared metrics + keep/discard rule. Do not edit during a research run. |
| `seeds/train.txt` | ~50 seeds for fast iteration. |
| `seeds/validation.txt` | ~200 seeds. Gates keep/discard decisions. |
| `seeds/blind.txt` | Held-out seeds. Used rarely. |
| `results.tsv` | Append-only experiment ledger. One row per kept or discarded run. |
| `memory.md` | Human notes: what we tried, what we learned, why we stopped. |
| `opponents/` | Hand-coded reference league. See `opponents/README.md`. |
| `archives/` | Frozen previous-best versions of `agent/policy.py`. |

`opponents/` (different styles, never changes) and `archives/` (frozen
ancestors of our own policy, grows over time) are intentionally
separate. `--opponents league` in `run_tournament.py` expands to the
former only.

Canonical opponent pool:

```
--opponents random,league
```

`league` expands to every `*.py` in `research/opponents/`, which holds
the full reference roster (idle, nearest-planet sniper, production
greedy, production-weighted greedy, aggressive, random-legal). `random`
remains the kaggle_environments built-in.

## The loop

For each experiment:

1. Read `results.tsv` and `memory.md`. Pick one hypothesis.
2. Edit ONLY `agent/*.py` (or a research script). Keep the change small.
3. `python research/run_tournament.py --seeds train ...` (sanity check).
4. `pytest tests/` (must pass, including hard cases).
5. `python research/run_tournament.py --seeds validation ...` if (3) looked good.
6. `research/score.py::keep_or_discard` decides. Append to `results.tsv`.
7. Write one paragraph in `memory.md`.

## Off-limits during a run

`score.py`, `seeds/validation.txt`, `seeds/blind.txt`, replay JSON
ground truth files, and the Kaggle environment itself. Changing these
mid-run means improving the measurement, not the policy.
