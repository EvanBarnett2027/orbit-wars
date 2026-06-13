"""Executable unit and legality checks for the heuristic agent."""

from types import SimpleNamespace

import pytest

from agents.heuristic.geometry import fleet_speed, segment_hits_sun
from agents.heuristic.main import agent


def point(x, y):
    return SimpleNamespace(x=x, y=y)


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
