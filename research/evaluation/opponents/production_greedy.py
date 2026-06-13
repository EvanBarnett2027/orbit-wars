"""Production-only greedy reference.

Picks the highest-production planet we don't own (ties broken by lowest
garrison) and sends just enough ships to capture it. No distance, no
travel-time, no sun-path filtering -- pure tunnel vision on production.

Useful as a benchmark for "what if I cared about production but
nothing else?". Tends to over-extend on the far side of the board.
"""

import math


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

    targets.sort(key=lambda p: (-int(p[6]), int(p[5])))

    moves = []
    used = set()
    for source in sorted(my, key=lambda p: int(p[5]), reverse=True):
        for t in targets:
            if t[0] in used:
                continue
            ships_needed = int(t[5]) + 1
            if int(source[5]) >= ships_needed:
                angle = math.atan2(t[3] - source[3], t[2] - source[2])
                moves.append([source[0], angle, ships_needed])
                used.add(t[0])
                break

    return moves
