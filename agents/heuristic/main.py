"""Deterministic heuristic Kaggle agent."""

try:
    from .state import legalize_moves, parse_state
    from .tactics import choose_moves
except (ImportError, KeyError):
    # Flat layout inside the Kaggle submission tarball. Kaggle execs this
    # file in a bare globals dict with no __name__, so the relative import
    # above raises KeyError("'__name__' not in globals") rather than
    # ImportError -- both must be caught or the agent fails to load and
    # silently emits no moves.
    from state import legalize_moves, parse_state
    from tactics import choose_moves


def agent(obs):
    state = parse_state(obs)
    return legalize_moves(state, choose_moves(state))
