"""Random-legal reference. One move per turn: random owned source,
random angle in [-pi, pi], random ship count in [1, garrison].

Seeding is deterministic on a stable hash of (player, step, planet
ids) so a given (map seed, opponent) pair produces the same fleets on
every rerun -- without this, results.tsv would not be reproducible.
The PYTHONHASHSEED-randomized built-in hash is avoided by using
hashlib.

This is a noisier stressor than the built-in `random` agent.
"""

import hashlib
import math
import random


def _get(obs, name, default=None):
    if isinstance(obs, dict):
        return obs.get(name, default)
    return getattr(obs, name, default)


def _seed(player, step, planets):
    key = repr((int(player), int(step), tuple(int(p[0]) for p in planets)))
    return int(hashlib.sha1(key.encode()).hexdigest()[:8], 16)


def agent(obs):
    player = _get(obs, "player", 0)
    planets = _get(obs, "planets", []) or []
    step = _get(obs, "step", 0) or 0

    my = [p for p in planets if len(p) > 6 and p[1] == player and int(p[5]) > 0]
    if not my:
        return []

    rng = random.Random(_seed(player, step, planets))
    source = rng.choice(my)
    ships = rng.randint(1, max(1, int(source[5])))
    angle = rng.uniform(-math.pi, math.pi)
    return [[source[0], angle, ships]]
