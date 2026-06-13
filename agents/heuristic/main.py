"""Deterministic heuristic Kaggle agent."""

try:
    from .state import legalize_moves, parse_state
    from .tactics import choose_moves
except ImportError:  # Flat layout inside the Kaggle submission tarball.
    from state import legalize_moves, parse_state
    from tactics import choose_moves


def agent(obs):
    state = parse_state(obs)
    return legalize_moves(state, choose_moves(state))
