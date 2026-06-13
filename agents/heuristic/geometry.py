"""Pure geometry primitives. No game-state mutation here."""

import math


CENTER = (50.0, 50.0)
SUN_RADIUS = 10.0
SUN_SAFETY_BUFFER = 0.35
MAX_FLEET_SPEED = 6.0
MAX_SPEED_SHIPS = 1000.0
ROTATION_RADIUS_LIMIT = 50.0


def distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def is_orbiting(planet):
    """True iff the planet rotates about the sun (inner planets). Static
    outer planets keep a fixed position, matching the engine's rule."""
    r = math.hypot(planet.x - CENTER[0], planet.y - CENTER[1])
    return r + planet.radius < ROTATION_RADIUS_LIMIT


def lead_angle(source, target, ships, angular_velocity):
    """Launch angle that intercepts an orbiting target.

    The engine rotates inner planets by ``angular_velocity`` rad/step, so a
    fleet aimed at the target's *current* position arrives where the target
    no longer is. Solve (by a few deterministic fixed-point steps) for the
    travel time ``t`` such that the straight-line fleet meets the target's
    future position, then aim there. Static targets fall back to a direct
    aim. No league opponent leads its targets, so capturing orbiting planets
    is a structural edge.
    """
    if angular_velocity == 0.0 or not is_orbiting(target):
        return math.atan2(target.y - source.y, target.x - source.x)

    cx, cy = CENTER
    r = math.hypot(target.x - cx, target.y - cy)
    theta0 = math.atan2(target.y - cy, target.x - cx)
    speed = fleet_speed(ships)

    t = math.hypot(target.x - source.x, target.y - source.y) / speed
    px, py = target.x, target.y
    for _ in range(6):
        ang = theta0 + angular_velocity * t
        px = cx + r * math.cos(ang)
        py = cy + r * math.sin(ang)
        t_new = math.hypot(px - source.x, py - source.y) / speed
        if abs(t_new - t) < 1e-3:
            break
        t = t_new

    return math.atan2(py - source.y, px - source.x)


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
