"""JAX re-implementation of the Orbit Wars engine (2-player, no comets).

Mirrors kaggle_environments/envs/orbit_wars/orbit_wars.py interpreter():
turn order, fleet-speed formula, swept-pair continuous collision, sun and
bounds removal, combat resolution, rotation, scoring, termination. Every
function is pure and shape-static, so the whole thing vmaps/jits across
thousands of games. See tests/test_rl_env.py for the semantics pins.

Planet positions are derived, not stored: pos(t) = center + orb_r *
(cos, sin)(angle0 + omega * t) for orbiting planets, initial pos otherwise
(identical closed form to the engine, which recomputes from
initial_planets each tick).
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .config import Config
from .features import Board

BOARD = 100.0
CENTER = 50.0
SUN_RADIUS = 10.0
ROT_LIMIT = 50.0
MAX_SPEED = 6.0


class EnvState(NamedTuple):
    # static per episode -------------------------------------------------
    exists: jnp.ndarray    # (P,) bool
    pos0: jnp.ndarray      # (P,2) f32  initial positions
    radius: jnp.ndarray    # (P,) f32
    prod: jnp.ndarray      # (P,) i32
    orb_r: jnp.ndarray     # (P,) f32  distance of pos0 from center
    angle0: jnp.ndarray    # (P,) f32  initial orbital angle
    is_orb: jnp.ndarray    # (P,) bool orb_r + radius < 50
    omega: jnp.ndarray     # ()   f32  rotation speed
    # dynamic --------------------------------------------------------------
    t: jnp.ndarray         # ()   i32
    owner: jnp.ndarray     # (P,) i32  -1 neutral / 0 / 1
    ships: jnp.ndarray     # (P,) i32
    f_alive: jnp.ndarray   # (F,) bool
    f_owner: jnp.ndarray   # (F,) i32
    f_pos: jnp.ndarray     # (F,2) f32
    f_angle: jnp.ndarray   # (F,) f32
    f_ships: jnp.ndarray   # (F,) i32


class Moves(NamedTuple):
    """Already-decoded launches: one optional launch per planet per player."""
    send: jnp.ndarray   # (2,P) i32  ships to send (0 = no launch)
    angle: jnp.ndarray  # (2,P) f32  launch direction


def fleet_speed(ships):
    """speed = 1 + (max-1) * (ln s / ln 1000)^1.5, capped at max (engine formula)."""
    s = jnp.maximum(ships.astype(jnp.float32), 1.0)
    scale = (jnp.log(s) / jnp.log(1000.0)) ** 1.5
    return jnp.minimum(1.0 + (MAX_SPEED - 1.0) * scale, MAX_SPEED)


def planet_pos(state: EnvState, t) -> jnp.ndarray:
    """(P,2) positions at tick t."""
    ang = state.angle0 + state.omega * t.astype(jnp.float32)
    orb = CENTER + state.orb_r[:, None] * jnp.stack(
        [jnp.cos(ang), jnp.sin(ang)], axis=-1)
    return jnp.where(state.is_orb[:, None], orb, state.pos0)


def scores(state: EnvState) -> jnp.ndarray:
    """(2,) total ships on planets + in fleets per player (the game's score)."""
    def one(p):
        on_planets = jnp.sum(jnp.where(state.owner == p, state.ships, 0))
        in_fleets = jnp.sum(jnp.where(state.f_alive & (state.f_owner == p),
                                      state.f_ships, 0))
        return on_planets + in_fleets
    return jnp.stack([one(0), one(1)])


def to_board(state: EnvState) -> Board:
    """Snapshot the state in the frame-agnostic format features.py consumes."""
    return Board(
        exists=state.exists,
        pos=planet_pos(state, state.t),
        radius=state.radius,
        prod=state.prod,
        owner=state.owner,
        ships=state.ships,
        is_orb=state.is_orb,
        orb_r=state.orb_r,
        omega=state.omega,
        t=state.t,
        f_alive=state.f_alive,
        f_owner=state.f_owner,
        f_pos=state.f_pos,
        f_dir=jnp.stack([jnp.cos(state.f_angle), jnp.sin(state.f_angle)], -1),
        f_speed=fleet_speed(state.f_ships),
        f_ships=state.f_ships,
    )


def reset(rng, bank: dict, cfg: Config) -> EnvState:
    """Sample a board from the bank, place the two home planets, roll omega."""
    P, F = cfg.n_planets, cfg.max_fleets
    k_map, k_grp, k_om = jax.random.split(rng, 3)

    m = jax.random.randint(k_map, (), 0, bank["pos"].shape[0])
    pos0 = bank["pos"][m]
    radius = bank["radius"][m]
    ships = bank["ships"][m]
    prod = bank["prod"][m]
    n = bank["n_planets"][m]
    exists = jnp.arange(P) < n

    # Home group: random symmetric group of 4. Engine gives player 0 the
    # group's first copy and player 1 its fourth (the 180-degree twin),
    # both with 10 ships.
    g = jax.random.randint(k_grp, (), 0, jnp.maximum(n // 4, 1))
    owner = jnp.full((P,), -1, jnp.int32)
    owner = owner.at[g * 4].set(0).at[g * 4 + 3].set(1)
    ships = ships.at[g * 4].set(10).at[g * 4 + 3].set(10)

    d = pos0 - CENTER
    orb_r = jnp.sqrt(jnp.sum(d * d, axis=-1))
    return EnvState(
        exists=exists,
        pos0=pos0,
        radius=radius,
        prod=prod.astype(jnp.int32),
        orb_r=orb_r,
        angle0=jnp.arctan2(d[:, 1], d[:, 0]),
        is_orb=exists & (orb_r + radius < ROT_LIMIT),
        omega=jax.random.uniform(k_om, (), minval=0.025, maxval=0.05),
        t=jnp.int32(0),
        owner=owner,
        ships=ships.astype(jnp.int32),
        f_alive=jnp.zeros((F,), bool),
        f_owner=jnp.zeros((F,), jnp.int32),
        f_pos=jnp.zeros((F, 2), jnp.float32),
        f_angle=jnp.zeros((F,), jnp.float32),
        f_ships=jnp.zeros((F,), jnp.int32),
    )


def _swept_hit(A, B, P0, P1, r):
    """Vectorized engine swept_pair_hit: fleet segment A->B (F,2) vs planet
    chord P0->P1 (P,2) with radius r (P,). Returns (F,P) bool."""
    d0 = A[:, None, :] - P0[None, :, :]
    dv = (B - A)[:, None, :] - (P1 - P0)[None, :, :]
    a = jnp.sum(dv * dv, axis=-1)
    b = 2.0 * jnp.sum(d0 * dv, axis=-1)
    c = jnp.sum(d0 * d0, axis=-1) - r[None, :] ** 2
    disc = b * b - 4.0 * a * c
    sq = jnp.sqrt(jnp.maximum(disc, 0.0))
    t1 = (-b - sq) / (2.0 * a + 1e-30)
    t2 = (-b + sq) / (2.0 * a + 1e-30)
    moving = (disc >= 0.0) & (t2 >= 0.0) & (t1 <= 1.0)
    return jnp.where(a < 1e-12, c <= 0.0, moving)


def _seg_point_dist(p, v, w):
    """Distance from point p (2,) to segments v->w (F,2)."""
    l2 = jnp.sum((w - v) ** 2, axis=-1)
    t = jnp.clip(jnp.sum((p - v) * (w - v), axis=-1) / jnp.maximum(l2, 1e-12), 0.0, 1.0)
    proj = v + t[:, None] * (w - v)
    return jnp.sqrt(jnp.sum((p - proj) ** 2, axis=-1))


def step(state: EnvState, moves: Moves, cfg: Config):
    """One engine tick. Returns (state', reward_p0, done, info).

    reward_p0 = delta(score0 - score1)/scale, +/- win bonus at termination.
    Player 1's reward is the negation (zero-sum).
    """
    P, F = cfg.n_planets, cfg.max_fleets
    diff_before = scores(state)
    pos_t = planet_pos(state, state.t)

    # -- 1. fleet launch (engine: validate owner & garrison, spawn just
    #       outside the planet radius; we additionally need a free slot) ----
    send = moves.send          # (2,P)
    ok = (send > 0) & (send <= state.ships[None, :]) & state.exists[None, :]
    ok = ok & (state.owner[None, :] == jnp.arange(2)[:, None])
    ok_flat = ok.reshape(-1)                                   # (2P,)

    free = ~state.f_alive
    free_rank = jnp.cumsum(free) - 1                           # (F,)
    # slot_of_rank[r] = index of the r-th free fleet slot
    slot_of_rank = jnp.full((2 * P,), -1, jnp.int32).at[
        jnp.where(free, free_rank, 2 * P)].set(jnp.arange(F), mode="drop")
    launch_rank = jnp.cumsum(ok_flat) - 1
    slot = jnp.where(ok_flat, slot_of_rank[jnp.clip(launch_rank, 0, 2 * P - 1)], -1)
    ok_flat = ok_flat & (slot >= 0)

    angle_flat = moves.angle.reshape(-1)
    send_flat = send.reshape(-1)
    pidx = jnp.tile(jnp.arange(P), 2)
    powner = jnp.repeat(jnp.arange(2), P)
    spawn = (pos_t[pidx]
             + jnp.stack([jnp.cos(angle_flat), jnp.sin(angle_flat)], -1)
             * (state.radius[pidx] + 0.1)[:, None])

    sl = jnp.where(ok_flat, slot, F)  # F = dropped
    f_alive = state.f_alive.at[sl].set(True, mode="drop")
    f_owner = state.f_owner.at[sl].set(powner, mode="drop")
    f_pos = state.f_pos.at[sl].set(spawn, mode="drop")
    f_angle = state.f_angle.at[sl].set(angle_flat, mode="drop")
    f_ships = state.f_ships.at[sl].set(send_flat, mode="drop")

    deduct = jnp.sum(jnp.where(ok_flat, send_flat, 0)[:, None]
                     * (pidx[:, None] == jnp.arange(P)[None, :]), axis=0)
    ships = state.ships - deduct.astype(jnp.int32)

    # -- 2. production (owned planets only, after launch) -------------------
    ships = ships + jnp.where(state.owner >= 0, state.prod, 0)

    # -- 3. fleet movement with swept collision vs moving planets -----------
    pos_t1 = planet_pos(state, state.t + 1)
    speed = fleet_speed(f_ships)
    delta = jnp.stack([jnp.cos(f_angle), jnp.sin(f_angle)], -1) * speed[:, None]
    new_pos = f_pos + delta

    hit = _swept_hit(f_pos, new_pos, pos_t, pos_t1, state.radius)  # (F,P)
    hit = hit & f_alive[:, None] & state.exists[None, :]
    hit_any = jnp.any(hit, axis=1)
    hit_idx = jnp.argmax(hit, axis=1)          # first planet in id order

    oob = ((new_pos[:, 0] < 0) | (new_pos[:, 0] > BOARD)
           | (new_pos[:, 1] < 0) | (new_pos[:, 1] > BOARD))
    sun = _seg_point_dist(jnp.array([CENTER, CENTER]), f_pos, new_pos) < SUN_RADIUS
    f_alive = f_alive & ~hit_any & ~oob & ~sun
    f_pos = new_pos

    # -- 4. combat: sum arrivals per (planet, owner); engine resolves the
    #       two largest against each other, then survivor vs garrison -------
    arr_idx = jnp.where(hit_any, hit_idx, P)
    a0 = jnp.zeros((P,), jnp.int32).at[arr_idx].add(
        jnp.where(hit_any & (f_owner == 0), f_ships, 0), mode="drop")
    a1 = jnp.zeros((P,), jnp.int32).at[arr_idx].add(
        jnp.where(hit_any & (f_owner == 1), f_ships, 0), mode="drop")

    atk = jnp.abs(a0 - a1)                     # ties annihilate
    atk_owner = jnp.where(a0 > a1, 0, 1)
    owner = state.owner
    reinforce = (owner == atk_owner) & (atk > 0)
    ships = jnp.where(reinforce, ships + atk, ships)
    rem = ships - atk                          # attack vs garrison
    attacked = (~reinforce) & (atk > 0)
    captured = attacked & (rem < 0)            # engine: strictly below zero flips
    owner = jnp.where(captured, atk_owner, owner)
    ships = jnp.where(attacked, jnp.abs(rem), ships)

    # -- 5. termination & reward -------------------------------------------
    t = state.t + 1
    state = state._replace(t=t, owner=owner, ships=ships, f_alive=f_alive,
                           f_owner=f_owner, f_pos=f_pos, f_angle=f_angle,
                           f_ships=f_ships)

    sc = scores(state)
    alive0 = jnp.any((owner == 0) & state.exists) | jnp.any(f_alive & (f_owner == 0))
    alive1 = jnp.any((owner == 1) & state.exists) | jnp.any(f_alive & (f_owner == 1))
    done = (t >= cfg.episode_steps) | (~alive0) | (~alive1)

    shaped = (sc[0] - sc[1] - (diff_before[0] - diff_before[1])).astype(
        jnp.float32) / cfg.shaping_scale
    win0 = jnp.sign(sc[0] - sc[1]).astype(jnp.float32)
    reward0 = shaped + jnp.where(done, cfg.win_bonus * win0, 0.0)

    info = {"score0": sc[0], "score1": sc[1], "win0": win0}
    return state, reward0, done, info
