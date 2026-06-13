"""NumPy-only Orbit Wars Kaggle agent that runs a trained checkpoint.

This is what gets submitted to Kaggle (no JAX in the sandbox). It rebuilds
the exact training-time pipeline -- featurize -> network forward -> argmax ->
decode -- using the same shared code (features.py, network.py) with xp=numpy.

Bundle this file with features.py, network.py, config.py, and weights.npz.
"""

import os

import numpy as np

try:
    from . import features as F
    from . import network as N
    from .config import Config
except (ImportError, KeyError):  # flat layout inside the Kaggle submission tarball.
    # Kaggle's loader execs main.py in a bare namespace with no __name__, so the
    # relative import raises KeyError (not ImportError) -- catch both or the agent
    # silently fails to load and sits idle. (Same fix as agents/heuristic/main.py.)
    import features as F
    import network as N
    from config import Config

CFG = Config()
DEFAULT_WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "weights.npz")


def _load_params(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def _board_from_obs(obs, cfg: Config):
    """Kaggle observation -> (Board, slot->planet-id map).

    Comets are excluded from the slots entirely: the policy was trained
    without them, so it neither sees nor targets them (documented gap).
    """
    P, Fm = cfg.n_planets, cfg.max_fleets
    comet_ids = set(obs.get("comet_planet_ids", []) or [])
    rows = [p for p in obs.get("planets", []) if p[0] not in comet_ids][:P]
    fl = [f for f in obs.get("fleets", [])][:Fm]

    exists = np.zeros(P, bool)
    pos = np.zeros((P, 2))
    radius = np.zeros(P)
    prod = np.zeros(P)
    owner = np.full(P, -1)
    ships = np.zeros(P)
    ids = np.full(P, -1, int)
    for i, p in enumerate(rows):
        ids[i], owner[i] = int(p[0]), int(p[1])
        pos[i] = (p[2], p[3])
        radius[i], ships[i], prod[i] = p[4], p[5], p[6]
        exists[i] = True
    d = pos - F.CENTER
    orb_r = np.sqrt((d ** 2).sum(-1))
    is_orb = exists & (orb_r + radius < F.ROT_LIMIT)

    f_alive = np.zeros(Fm, bool)
    f_owner = np.zeros(Fm, int)
    f_pos = np.zeros((Fm, 2))
    f_dir = np.zeros((Fm, 2))
    f_ships = np.zeros(Fm)
    for i, f in enumerate(fl):
        f_alive[i], f_owner[i] = True, int(f[1])
        f_pos[i] = (f[2], f[3])
        f_dir[i] = (np.cos(f[4]), np.sin(f[4]))
        f_ships[i] = f[6]

    board = F.Board(
        exists=exists, pos=pos, radius=radius, prod=prod, owner=owner,
        ships=ships, is_orb=is_orb, orb_r=orb_r,
        omega=float(obs.get("angular_velocity", 0.0375)),
        t=float(obs.get("step", 0)),
        f_alive=f_alive, f_owner=f_owner, f_pos=f_pos, f_dir=f_dir,
        f_speed=F.fleet_speed(np, f_ships), f_ships=f_ships)
    return board, ids


def _act(params, obs):
    player = int(obs.get("player", 0))
    board, ids = _board_from_obs(obs, CFG)

    # 2-player seats match training exactly: features flips the board 180
    # degrees for seat 1 (player 1's home is player 0's 180-degree twin).
    # Seats 2/3 only occur in 4-player games, which this policy wasn't
    # trained for; we fall back to treating them like seat 1.
    seat = player if player <= 1 else 1
    if player > 1:
        board = board._replace(
            owner=np.where(board.owner == player, 1,
                           np.where(board.owner >= 0, 0, -1)),
            f_owner=np.where(board.f_owner == player, 1, 0))

    pf, gf, tmask, smask = F.obs_features(np, board, seat, CFG)
    tgt, frac = N.greedy_actions(np, params, pf, gf, tmask, smask)
    send, ang = F.decode(np, board, seat, tgt, frac, CFG)

    return [[int(ids[i]), float(ang[i]), int(send[i])]
            for i in range(CFG.n_planets) if send[i] > 0 and ids[i] >= 0]


def make_agent(weights_path, strict=False):
    """Build an agent callable for a given checkpoint (used by evaluate.py)."""
    params = _load_params(weights_path)

    def agent_fn(obs, config=None):
        if strict:
            return _act(params, obs)
        try:
            return _act(params, obs)
        except Exception:
            return []

    return agent_fn


_params = None


def agent(obs, config=None):
    """Kaggle entry point. Never raises -- a crash would forfeit the game."""
    global _params
    try:
        if _params is None:
            _params = _load_params(DEFAULT_WEIGHTS)
        return _act(_params, obs)
    except Exception:
        return []
