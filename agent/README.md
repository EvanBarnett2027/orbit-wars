# agent/

Submitted Orbit Wars policy. **This is the only directory bundled into the
Kaggle tarball.**

| File | Purpose |
|------|---------|
| `main.py` | Kaggle entry point. Re-exports `agent` from `policy`. |
| `policy.py` | The `agent(obs)` function. Deterministic, runtime-safe. |
| `state.py` | Observation parsing, derived features, move legalization. |
| `geometry.py` | Distance, fleet speed, sun checks, orbit/comet prediction, intercept. |
| `tactics.py` | Expansion, defense, comet, late-game, and coordination sub-policies. |

## Hard runtime rules

- No network access.
- No reads outside this directory at runtime.
- Must return moves within the per-turn timeout (default 1.0s).
- Deterministic: same `obs` -> same moves.

## Bundling for Kaggle

From the repo root:

```bash
tar -czf submission.tar.gz -C agent main.py policy.py state.py geometry.py tactics.py
kaggle competitions submit orbit-wars -f submission.tar.gz -m "vN: <short description>"
```

If a single-file submission is preferred, inline the four module files
into `main.py` before tarring. Do not try to import from `research/`.
