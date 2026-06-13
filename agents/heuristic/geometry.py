"""Pure geometry primitives. No game-state mutation here."""

import math


CENTER = (50.0, 50.0)
SUN_RADIUS = 10.0
SUN_SAFETY_BUFFER = 0.35
MAX_FLEET_SPEED = 6.0
MAX_SPEED_SHIPS = 1000.0


def distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def fleet_speed(ships):
    if ships <= 1:
        return 1.0

    capped = min(float(ships), MAX_SPEED_SHIPS)
    scale = (math.log(capped) / math.log(MAX_SPEED_SHIPS)) ** 1.5
    return 1.0 + (MAX_FLEET_SPEED - 1.0) * min(1.0, scale)


def segment_hits_sun(source, target):
    ax, ay = source.x, source.y
    bx, by = target.x, target.y
    cx, cy = CENTER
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
