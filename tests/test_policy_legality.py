"""
Property tests for agent/policy.py.

For each observation pulled from a saved replay:
  - every move's from_planet_id is owned by the player
  - every move's ships > 0 and is an int
  - sum of ships launched from a planet <= that planet's current ships
  - move list length is finite (no infinite generators)

These are cheap and catch the entire class of bugs that get an agent
disqualified before strategy even matters.
"""
