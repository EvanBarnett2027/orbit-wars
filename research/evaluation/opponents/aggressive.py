"""Aggressive reference: every turn, every owned planet launches 80%
of its ships at the nearest non-owned target. No reserves, no
sun-path filtering.

Frequently empties planets, but creates a lot of fleet pressure and
constant tempo. A good stress test for the candidate's defense and
reinforcement logic.
"""

import math


LAUNCH_FRACTION = 0.8


def _get(obs, name, default=None):
    if isinstance(obs, dict):
        return obs.get(name, default)
    return getattr(obs, name, default)


def agent(obs):
    player = _get(obs, "player", 0)
    planets = _get(obs, "planets", []) or []

    my = [p for p in planets if len(p) > 6 and p[1] == player]
    targets = [p for p in planets if len(p) > 6 and p[1] != player]
    if not my or not targets:
        return []

    moves = []
    for source in my:
        ships = int(int(source[5]) * LAUNCH_FRACTION)
        if ships < 1:
            continue
        nearest = min(
            targets,
            key=lambda t: math.hypot(source[2] - t[2], source[3] - t[3]),
        )
        angle = math.atan2(nearest[3] - source[3], nearest[2] - source[2])
        moves.append([source[0], angle, ships])

    return moves
