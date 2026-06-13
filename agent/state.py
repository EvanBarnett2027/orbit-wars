"""Observation parsing, derived features, and move legalization."""

from collections import namedtuple


Planet = namedtuple("Planet", "id owner x y radius ships production")
Fleet = namedtuple("Fleet", "id owner x y angle from_planet_id ships")


class GameState:
    __slots__ = (
        "player",
        "planets",
        "fleets",
        "my_planets",
        "enemy_planets",
        "neutral_planets",
        "targets",
        "comet_ids",
        "angular_velocity",
        "step",
    )

    def __init__(
        self,
        player,
        planets,
        fleets,
        comet_ids,
        angular_velocity,
        step,
    ):
        self.player = player
        self.planets = planets
        self.fleets = fleets
        self.comet_ids = comet_ids
        self.angular_velocity = angular_velocity
        self.step = step
        self.my_planets = [p for p in planets if p.owner == player]
        self.enemy_planets = [
            p for p in planets if p.owner != player and p.owner != -1
        ]
        self.neutral_planets = [p for p in planets if p.owner == -1]
        self.targets = [p for p in planets if p.owner != player]


def _get(obs, name, default=None):
    if isinstance(obs, dict):
        return obs.get(name, default)
    return getattr(obs, name, default)


def parse_state(obs):
    player = _get(obs, "player", 0)
    raw_planets = _get(obs, "planets", []) or []
    raw_fleets = _get(obs, "fleets", []) or []

    planets = [Planet(*p) for p in raw_planets]
    fleets = [Fleet(*f) for f in raw_fleets]

    comet_ids = frozenset(_get(obs, "comet_planet_ids", []) or [])
    angular_velocity = _get(obs, "angular_velocity", 0.0) or 0.0
    step = _get(obs, "step", 0) or 0

    return GameState(player, planets, fleets, comet_ids, angular_velocity, step)


def legalize_moves(state, moves):
    """Drop or clamp moves so the engine cannot reject them.

    Rules:
      - source planet must be owned by us;
      - ship count is coerced to a positive int;
      - the total ships launched from a single source cannot exceed
        that planet's current garrison.
    """
    owned = {p.id: p for p in state.my_planets}
    spent = {}
    legal = []

    for move in moves:
        if len(move) < 3:
            continue
        from_id, angle, ships = move[0], move[1], move[2]

        source = owned.get(from_id)
        if source is None:
            continue

        try:
            ships = int(ships)
        except (TypeError, ValueError):
            continue
        if ships <= 0:
            continue

        available = int(source.ships) - spent.get(from_id, 0)
        if available <= 0:
            continue
        ships = min(ships, available)

        legal.append([from_id, float(angle), ships])
        spent[from_id] = spent.get(from_id, 0) + ships

    return legal
