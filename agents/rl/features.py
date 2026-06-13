"""Observation featurization + action decoding, shared by training and deploy.

Every function takes the array module `xp` as its first argument and uses
only operations common to numpy and jax.numpy. Training passes jax.numpy
(and jits/vmaps these); the Kaggle agent passes numpy. One implementation,
zero train/deploy skew.

Frames: the network always sees the board from "player 0 in the home
quadrant" perspective. `seat=1` flips the board 180 degrees (player 1's home
is the 180-degree twin of player 0's). Action *indices* (which planet slot
attacks which) are frame-independent, so `decode` works in the true frame
and needs no un-flipping.
"""

from typing import NamedTuple

try:
    from .config import Config
except ImportError:          # flat layout inside the Kaggle submission tarball
    from config import Config

BOARD = 100.0
CENTER = 50.0
SUN_RADIUS = 10.0
ROT_LIMIT = 50.0
MAX_SPEED = 6.0
SUN_MASK_BUFFER = 0.5     # extra clearance before a target is deemed reachable
HIT_BUFFER = 1.0          # slack when predicting which planet a fleet will hit
NOMINAL_SPEED = 4.0       # speed assumed when pre-computing target masks
INF = 1e9

N_PLANET_FEATS = 17
N_GLOBAL_FEATS = 8


class Board(NamedTuple):
    """Frame-agnostic snapshot of the game, as padded arrays.

    Owners are in *seat space* relative to the observing player when built
    by the deployment agent (me=0, opponent=1); in training they are the real seat
    ids and `seat` selects the perspective.
    """
    exists: object   # (P,) bool
    pos: object      # (P,2) current positions
    radius: object   # (P,)
    prod: object     # (P,)
    owner: object    # (P,) -1/0/1
    ships: object    # (P,)
    is_orb: object   # (P,) bool
    orb_r: object    # (P,)
    omega: object    # ()
    t: object        # ()
    f_alive: object  # (F,) bool
    f_owner: object  # (F,)
    f_pos: object    # (F,2)
    f_dir: object    # (F,2) unit headings
    f_speed: object  # (F,)
    f_ships: object  # (F,)


def fleet_speed(xp, ships):
    s = xp.maximum(ships * 1.0, 1.0)
    scale = (xp.log(s) / xp.log(1000.0)) ** 1.5
    return xp.minimum(1.0 + (MAX_SPEED - 1.0) * scale, MAX_SPEED)


def _flip(b: Board, xp, flip: bool) -> Board:
    """180-degree rotation about the board center (an isometry)."""
    if not flip:
        return b
    return b._replace(pos=BOARD - b.pos, f_pos=BOARD - b.f_pos, f_dir=-b.f_dir)


def _seg_center_clear(xp, src, dst):
    """(P,2),(P,P,2) -> (P,P) min distance from segment src_i->dst_ij to sun center."""
    v = src[:, None, :]
    w = dst
    l2 = xp.sum((w - v) ** 2, axis=-1)
    c = xp.stack([xp.full(l2.shape, CENTER), xp.full(l2.shape, CENTER)], axis=-1)
    t = xp.clip(xp.sum((c - v) * (w - v), axis=-1) / xp.maximum(l2, 1e-12), 0.0, 1.0)
    proj = v + t[..., None] * (w - v)
    return xp.sqrt(xp.sum((c - proj) ** 2, axis=-1))


def _incoming(xp, b: Board, cfg: Config):
    """Per-planet incoming-ship totals, split friend(seat0)/enemy x 3 ETA buckets.

    A fleet is "incoming" to the first planet whose body its forward ray
    passes within radius+buffer of -- a cheap static approximation of the
    engine's swept collision, good enough as a feature.
    Returns (P, 6): [friend b1,b2,b3, enemy b1,b2,b3], log-scaled.
    """
    vec = b.pos[None, :, :] - b.f_pos[:, None, :]            # (F,P,2)
    along = xp.sum(vec * b.f_dir[:, None, :], axis=-1)       # (F,P)
    perp2 = xp.sum(vec * vec, axis=-1) - along ** 2
    hit = (b.f_alive[:, None] & b.exists[None, :] & (along > 0.0)
           & (perp2 <= (b.radius[None, :] + HIT_BUFFER) ** 2))
    along_m = xp.where(hit, along, INF)
    tgt = xp.argmin(along_m, axis=1)                         # (F,)
    valid = xp.min(along_m, axis=1) < INF
    onehot = (tgt[:, None] == xp.arange(b.pos.shape[0])[None, :]) & valid[:, None]
    eta = xp.sum(xp.where(onehot, along, 0.0), axis=1) / xp.maximum(b.f_speed, 1.0)

    cols = []
    for friend in (True, False):
        side = (b.f_owner == 0) if friend else (b.f_owner == 1)
        lo = 0.0
        for hi in cfg.eta_buckets:
            w = (side & valid & (eta > lo) & (eta <= hi)) * b.f_ships
            cols.append(xp.log1p(xp.sum(onehot * w[:, None], axis=0)) / 7.0)
            lo = hi
    return xp.stack(cols, axis=-1)


def obs_features(xp, b: Board, seat: int, cfg: Config):
    """-> planet_feats (P,17), global_feats (8,), tgt_mask (P,P+1), src_mask (P,)."""
    b = _flip(b, xp, seat == 1)
    P = b.pos.shape[0]
    ex = b.exists
    mine = ex & (b.owner == seat)
    enemy = ex & (b.owner >= 0) & (b.owner != seat)
    neutral = ex & (b.owner < 0)

    # seat-relative incoming aggregates: rebuild owner as 0=friend for _incoming
    b_rel = b._replace(f_owner=xp.where(b.f_owner == seat, 0, 1))
    inc = _incoming(xp, b_rel, cfg)

    pf = xp.stack([
        ex * 1.0, mine * 1.0, enemy * 1.0, neutral * 1.0,
        (b.pos[:, 0] - CENTER) / CENTER, (b.pos[:, 1] - CENTER) / CENTER,
        b.orb_r / CENTER, b.is_orb * 1.0,
        b.radius / 3.0, b.prod / 5.0, xp.log1p(b.ships * 1.0) / 7.0,
    ], axis=-1)
    pf = xp.concatenate([pf, inc], axis=-1) * ex[:, None]

    my_tot = xp.sum(xp.where(mine, b.ships, 0)) + xp.sum(
        xp.where(b.f_alive & (b.f_owner == seat), b.f_ships, 0))
    en_tot = xp.sum(xp.where(enemy, b.ships, 0)) + xp.sum(
        xp.where(b.f_alive & (b.f_owner != seat), b.f_ships, 0))
    tot_prod = xp.maximum(xp.sum(xp.where(ex, b.prod, 0)), 1)
    gf = xp.stack([
        b.t / cfg.episode_steps,
        (xp.log1p(my_tot * 1.0) - xp.log1p(en_tot * 1.0)) / 3.0,
        xp.sum(mine) / P, xp.sum(enemy) / P,
        xp.sum(xp.where(mine, b.prod, 0)) / tot_prod,
        xp.sum(xp.where(enemy, b.prod, 0)) / tot_prod,
        (b.omega - 0.0375) / 0.0125,
        xp.sum(b.f_alive) / b.f_alive.shape[0],
    ])

    src_mask = mine & (b.ships >= cfg.min_source_ships)

    # Target mask: target exists, isn't the source, and the (intercept-
    # predicted) flight path clears the sun. The "hold" column is always on.
    tau = xp.sqrt(xp.sum((b.pos[:, None, :] - b.pos[None, :, :]) ** 2, axis=-1)
                  ) / NOMINAL_SPEED                       # (P,P) rough ETA
    aim = _future_pos_pairs(xp, b, tau)                   # (P,P,2)
    clear = _seg_center_clear(xp, b.pos, aim) > SUN_RADIUS + SUN_MASK_BUFFER
    not_self = ~(xp.arange(P)[:, None] == xp.arange(P)[None, :])
    tmask = ex[None, :] & not_self & clear & src_mask[:, None]
    tgt_mask = xp.concatenate([tmask, xp.ones((P, 1), bool)], axis=1)

    return pf * 1.0, gf * 1.0, tgt_mask, src_mask


def _future_pos_pairs(xp, b: Board, tau):
    """(P,P) tau -> (P,P,2): position of target j at time tau_ij."""
    d = b.pos - CENTER
    ang = xp.arctan2(d[:, 1], d[:, 0])[None, :] + b.omega * tau
    orb = CENTER + b.orb_r[None, :, None] * xp.stack(
        [xp.cos(ang), xp.sin(ang)], axis=-1)
    return xp.where(b.is_orb[None, :, None], orb, b.pos[None, :, :])


def decode(xp, b: Board, seat, tgt_idx, frac_idx, cfg: Config):
    """(target slot, fraction) per planet -> (send (P,) int, angle (P,)).

    Works in the true frame. Solves the intercept aim for orbiting targets
    by iterating aim -> travel time -> aim (3 rounds, plenty at omega<=0.05).
    """
    P = b.pos.shape[0]
    fracs = xp.asarray(cfg.fractions)
    attack = (tgt_idx < P) & b.exists & (b.owner == seat) & (
        b.ships >= cfg.min_source_ships)
    j = xp.minimum(tgt_idx, P - 1)
    n = (b.ships * fracs[frac_idx]).astype(xp.int32)
    n = xp.where(attack & (n > 0), n, 0)

    speed = fleet_speed(xp, n)
    aim = b.pos[j]
    for _ in range(3):
        dist = xp.sqrt(xp.sum((aim - b.pos) ** 2, axis=-1))
        tau = dist / xp.maximum(speed, 1.0)
        d = b.pos[j] - CENTER
        ang = xp.arctan2(d[:, 1], d[:, 0]) + b.omega * tau
        orb = CENTER + b.orb_r[j][:, None] * xp.stack(
            [xp.cos(ang), xp.sin(ang)], axis=-1)
        aim = xp.where(b.is_orb[j][:, None], orb, b.pos[j])
    angle = xp.arctan2(aim[:, 1] - b.pos[:, 1], aim[:, 0] - b.pos[:, 0])
    return n, angle
