# research/archives/

Frozen previous-best policies, used as tournament opponents so the loop
cannot regress against its own ancestors.

Convention:

    archives/
      v001-aiming.py         # first kept after predictive aiming experiment
      v002-defense.py        # ...
      v003-comet.py          # ...

Each file is a complete, self-contained Kaggle agent (a single `agent`
function plus its helpers). When `agent/policy.py` improves and the
new version is kept, copy the policy into a single file here under
the next version number.

The "before" of the auto-research loop (the production-weighted
greedy that `agent/policy.py` was ported from in Step 3) does not
need its own entry here -- it already lives in
`research/opponents/production_weighted.py` and is part of every
tournament via the `league` shorthand.

Never edit a file after it has been added here -- frozen means frozen.
