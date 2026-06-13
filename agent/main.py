"""
Kaggle submission entry point.

This file is what Kaggle invokes. It must expose a top-level `agent(obs)`
function. Keep this file thin: do imports, parse the observation, and
delegate to `policy.agent`.

Constraints (do not violate at submit time):
  - No network access at runtime.
  - No reads from outside the bundled submission directory.
  - Must return within the per-turn action timeout (default 1s).
  - Returns a list of `[from_planet_id, angle_in_radians, num_ships]`.

When bundling a tar.gz for Kaggle, include this file at the root along
with policy.py, state.py, geometry.py, tactics.py, and any small data
files the policy needs.
"""

from policy import agent  # noqa: F401  -- re-exported for Kaggle
