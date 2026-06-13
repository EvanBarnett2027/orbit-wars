"""The submitted policy. Deterministic. Runtime-safe."""

from state import parse_state, legalize_moves
from tactics import choose_moves


def agent(obs):
    state = parse_state(obs)
    moves = choose_moves(state)
    return legalize_moves(state, moves)
