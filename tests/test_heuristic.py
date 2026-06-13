"""Executable unit and legality checks for the heuristic agent."""

from types import SimpleNamespace

import pytest

import math

from agents.heuristic.geometry import (
    CENTER,
    fleet_speed,
    is_orbiting,
    lead_angle,
    segment_hits_sun,
)
from agents.heuristic.main import agent


def point(x, y):
    return SimpleNamespace(x=x, y=y)


def planet(x, y, radius=1.0):
    return SimpleNamespace(x=x, y=y, radius=radius)


def test_is_orbiting_classifies_inner_vs_outer():
    # Inner planet (well inside the rotation limit of 50 from center).
    assert is_orbiting(planet(70.0, 50.0))
    # Outer/static planet (orbital radius + radius >= 50).
    assert not is_orbiting(planet(95.0, 95.0))


def test_lead_angle_static_target_is_direct():
    source = planet(20.0, 20.0)
    target = planet(95.0, 95.0)  # static
    direct = math.atan2(target.y - source.y, target.x - source.x)
    assert lead_angle(source, target, 50, 0.04) == pytest.approx(direct)


def test_lead_angle_zero_velocity_is_direct():
    source = planet(20.0, 20.0)
    target = planet(70.0, 50.0)  # orbiting, but no rotation this game
    direct = math.atan2(target.y - source.y, target.x - source.x)
    assert lead_angle(source, target, 50, 0.0) == pytest.approx(direct)


def test_lead_angle_leads_orbiting_target():
    """For an orbiting target the launch ray must point at where the target
    will be (consistent with the solved intercept), not where it is now."""
    source = planet(50.0, 95.0)
    target = planet(70.0, 50.0, radius=1.0)
    w = 0.04
    ships = 50
    ang = lead_angle(source, target, ships, w)
    direct = math.atan2(target.y - source.y, target.x - source.x)
    # The lead must differ from a naive direct aim.
    assert abs(ang - direct) > 1e-3

    # Intercept consistency: there is a travel time t at which the fleet,
    # moving along `ang` at its speed, reaches the target's future orbital
    # position. Find t along the ray and check the angular residual is tiny.
    cx, cy = CENTER
    r = math.hypot(target.x - cx, target.y - cy)
    theta0 = math.atan2(target.y - cy, target.x - cx)
    speed = fleet_speed(ships)

    t = math.hypot(target.x - source.x, target.y - source.y) / speed
    for _ in range(6):
        fx = cx + r * math.cos(theta0 + w * t)
        fy = cy + r * math.sin(theta0 + w * t)
        t = math.hypot(fx - source.x, fy - source.y) / speed
    fx = cx + r * math.cos(theta0 + w * t)
    fy = cy + r * math.sin(theta0 + w * t)
    ray = math.atan2(fy - source.y, fx - source.x)
    assert ray == pytest.approx(ang, abs=1e-3)


def test_fleet_speed_is_bounded_and_monotonic():
    speeds = [fleet_speed(ships) for ships in (1, 10, 100, 1000, 5000)]
    assert speeds == sorted(speeds)
    assert speeds[0] == 1.0
    assert speeds[-1] == pytest.approx(6.0)


def test_sun_intersection():
    assert segment_hits_sun(point(10, 50), point(90, 50))
    assert not segment_hits_sun(point(10, 10), point(90, 10))


def test_agent_emits_legal_moves():
    obs = {
        "player": 0,
        "step": 0,
        "planets": [
            [0, 0, 10.0, 10.0, 1.0, 40, 5],
            [1, -1, 20.0, 10.0, 1.0, 5, 3],
            [2, 1, 90.0, 90.0, 1.0, 20, 4],
        ],
        "fleets": [],
        "comet_planet_ids": [],
        "angular_velocity": 0.03,
    }

    moves = agent(obs)
    assert moves
    owned = {0: 40}
    spent = {}
    for source, angle, ships in moves:
        assert source in owned
        assert isinstance(angle, float)
        assert isinstance(ships, int) and ships > 0
        spent[source] = spent.get(source, 0) + ships
        assert spent[source] <= owned[source]
