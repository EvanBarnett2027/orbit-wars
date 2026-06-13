"""Nearest-planet sniper reference (league member).

For each owned planet, find the closest planet we don't own. If we
have enough ships to guarantee the capture (target garrison + 1),
send exactly that many. Otherwise wait and accumulate.

This is the tutorial-level strategy from context/example.py, copied
into the league. The original is left in context/ as a teaching aid.
"""

import math
from collections import namedtuple


Planet = namedtuple("Planet", "id owner x y radius ships production")


def agent(obs):
    moves = []
    player = obs.get("player", 0) if isinstance(obs, dict) else obs.player
    raw_planets = obs.get("planets", []) if isinstance(obs, dict) else obs.planets
    planets = [Planet(*p) for p in raw_planets]

    my_planets = [p for p in planets if p.owner == player]
    targets = [p for p in planets if p.owner != player]
    if not targets:
        return moves

    for mine in my_planets:
        nearest = None
        min_dist = float("inf")
        for t in targets:
            dist = math.hypot(mine.x - t.x, mine.y - t.y)
            if dist < min_dist:
                min_dist = dist
                nearest = t
        if nearest is None:
            continue

        ships_needed = nearest.ships + 1
        if mine.ships >= ships_needed:
            angle = math.atan2(nearest.y - mine.y, nearest.x - mine.x)
            moves.append([mine.id, angle, ships_needed])

    return moves
