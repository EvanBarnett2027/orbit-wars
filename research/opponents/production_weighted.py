"""Production-weighted greedy reference (league member).

For each owned planet, score every unowned planet by:
  - target production (high is good)
  - capture cost in ships
  - travel time at fleet speed
  - distance penalty
  - sun-path rejection (with a small safety buffer)
  - extra ships needed to overcome target growth during travel

Reserves a small garrison on every source planet, picks one attack
per source per turn, and prefers sources with more ships.

This is the "fully greedy with all the geometry" reference. It is what
agent/policy.py was ported from in Step 3 of docs/instructions.tex. It
is intentionally myopic -- no incoming-fleet defense, no predictive
aiming, no multi-planet coordination -- so it sits between the simpler
production_greedy reference and a real policy.
"""

import math
from collections import namedtuple


Planet = namedtuple("Planet", "id owner x y radius ships production")

BOARD_CENTER_X = 50.0
BOARD_CENTER_Y = 50.0
SUN_RADIUS = 10.0
SUN_SAFETY_BUFFER = 0.35
MAX_FLEET_SPEED = 6.0
MAX_SPEED_SHIPS = 1000.0

PRODUCTION_WEIGHT = 18.0
ENEMY_PRODUCTION_BONUS = 5.0
SHIP_COST_WEIGHT = 1.0
TRAVEL_TIME_WEIGHT = 1.25
DISTANCE_WEIGHT = 0.15
MIN_ATTACK_SCORE = 0.0


def _get(obs, name, default=None):
    if isinstance(obs, dict):
        return obs.get(name, default)
    return getattr(obs, name, default)


def _distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def _fleet_speed(ships):
    if ships <= 1:
        return 1.0

    capped_ships = min(float(ships), MAX_SPEED_SHIPS)
    speed_scale = (math.log(capped_ships) / math.log(MAX_SPEED_SHIPS)) ** 1.5
    return 1.0 + (MAX_FLEET_SPEED - 1.0) * min(1.0, speed_scale)


def _segment_hits_sun(source, target):
    ax, ay = source.x, source.y
    bx, by = target.x, target.y
    cx, cy = BOARD_CENTER_X, BOARD_CENTER_Y
    dx = bx - ax
    dy = by - ay
    length_sq = dx * dx + dy * dy

    if length_sq == 0:
        return False

    t = ((cx - ax) * dx + (cy - ay) * dy) / length_sq
    t = max(0.0, min(1.0, t))
    closest_x = ax + t * dx
    closest_y = ay + t * dy
    clearance = math.hypot(closest_x - cx, closest_y - cy)
    return clearance <= SUN_RADIUS + SUN_SAFETY_BUFFER


def _garrison_reserve(planet):
    return max(2, int(math.ceil(planet.production)))


def _ships_needed(source, target, player):
    needed = int(target.ships) + 1

    if target.owner != -1 and target.owner != player:
        distance = _distance(source, target)
        for _ in range(3):
            travel_time = distance / _fleet_speed(needed)
            expected_growth = int(math.ceil(target.production * travel_time))
            next_needed = int(target.ships) + expected_growth + 1
            if next_needed == needed:
                break
            needed = next_needed

    return max(1, needed)


def _target_score(source, target, player, ships_needed):
    if _segment_hits_sun(source, target):
        return None

    distance = _distance(source, target)
    travel_time = distance / _fleet_speed(ships_needed)
    production_value = target.production * PRODUCTION_WEIGHT
    enemy_bonus = 0.0

    if target.owner != -1 and target.owner != player:
        enemy_bonus = target.production * ENEMY_PRODUCTION_BONUS

    return (
        production_value
        + enemy_bonus
        - ships_needed * SHIP_COST_WEIGHT
        - travel_time * TRAVEL_TIME_WEIGHT
        - distance * DISTANCE_WEIGHT
    )


def _best_target_for(source, targets, player, assigned_targets):
    reserve = _garrison_reserve(source)
    available_ships = int(source.ships) - reserve

    if available_ships <= 0:
        return None

    best = None
    best_score = MIN_ATTACK_SCORE

    for target in targets:
        if target.id in assigned_targets:
            continue

        ships_needed = _ships_needed(source, target, player)
        if ships_needed > available_ships:
            continue

        score = _target_score(source, target, player, ships_needed)
        if score is None:
            continue

        if score > best_score:
            best_score = score
            best = (target, ships_needed)

    return best


def agent(obs):
    player = _get(obs, "player", 0)
    raw_planets = _get(obs, "planets", [])
    planets = [Planet(*p) for p in raw_planets]

    my_planets = [p for p in planets if p.owner == player]
    targets = [p for p in planets if p.owner != player]

    if not my_planets or not targets:
        return []

    moves = []
    assigned_targets = set()

    for source in sorted(my_planets, key=lambda p: p.ships, reverse=True):
        best = _best_target_for(source, targets, player, assigned_targets)
        if best is None:
            continue

        target, ships = best
        angle = math.atan2(target.y - source.y, target.x - source.x)
        moves.append([source.id, angle, ships])
        assigned_targets.add(target.id)

    return moves
