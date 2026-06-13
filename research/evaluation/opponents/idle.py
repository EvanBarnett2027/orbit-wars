"""Idle reference agent. Returns no moves, ever.

This is the league floor: the candidate should never lose to it and
should rarely tie. A surprise tie or loss here means we crashed,
timed out, or emptied our home planet for nothing.
"""


def agent(obs):
    return []
