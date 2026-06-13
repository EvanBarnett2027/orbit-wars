"""Tactical sub-policies. Each returns proposed moves; choose_moves stitches them."""

import math

try:
    from .geometry import distance, fleet_speed, lead_angle, segment_hits_sun
except ImportError:  # Flat layout inside the Kaggle submission tarball.
    from geometry import distance, fleet_speed, lead_angle, segment_hits_sun


PRODUCTION_WEIGHT = 18.0
ENEMY_PRODUCTION_BONUS = 5.0
SHIP_COST_WEIGHT = 1.0
TRAVEL_TIME_WEIGHT = 1.25
DISTANCE_WEIGHT = 0.15
MIN_ATTACK_SCORE = 0.0


def _garrison_reserve(planet):
    return max(2, int(math.ceil(planet.production)))


def _ships_needed(source, target, player):
    needed = int(target.ships) + 1

    if target.owner != -1 and target.owner != player:
        dist = distance(source, target)
        for _ in range(3):
            travel_time = dist / fleet_speed(needed)
            expected_growth = int(math.ceil(target.production * travel_time))
            next_needed = int(target.ships) + expected_growth + 1
            if next_needed == needed:
                break
            needed = next_needed

    return max(1, needed)


def _target_score(source, target, player, ships_needed):
    if segment_hits_sun(source, target):
        return None

    dist = distance(source, target)
    travel_time = dist / fleet_speed(ships_needed)
    production_value = target.production * PRODUCTION_WEIGHT
    enemy_bonus = 0.0

    if target.owner != -1 and target.owner != player:
        enemy_bonus = target.production * ENEMY_PRODUCTION_BONUS

    return (
        production_value
        + enemy_bonus
        - ships_needed * SHIP_COST_WEIGHT
        - travel_time * TRAVEL_TIME_WEIGHT
        - dist * DISTANCE_WEIGHT
    )


def _best_target_for(source, targets, player, assigned):
    reserve = _garrison_reserve(source)
    available = int(source.ships) - reserve
    if available <= 0:
        return None

    best = None
    best_score = MIN_ATTACK_SCORE

    for target in targets:
        if target.id in assigned:
            continue

        ships_needed = _ships_needed(source, target, player)
        if ships_needed > available:
            continue

        score = _target_score(source, target, player, ships_needed)
        if score is None:
            continue

        if score > best_score:
            best_score = score
            best = (target, ships_needed)

    return best


def expansion(state):
    """Production-weighted greedy expansion. One attack per source planet."""
    if not state.my_planets or not state.targets:
        return []

    moves = []
    assigned = set()

    for source in sorted(state.my_planets, key=lambda p: p.ships, reverse=True):
        best = _best_target_for(source, state.targets, state.player, assigned)
        if best is None:
            continue

        target, ships = best
        angle = lead_angle(source, target, ships, state.angular_velocity)
        moves.append([source.id, angle, ships])
        assigned.add(target.id)

    return moves


def choose_moves(state):
    return expansion(state)
