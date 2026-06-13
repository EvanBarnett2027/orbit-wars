"""Pin the JAX engine to the reference engine's semantics.

Run:  .venv/bin/python -m pytest tests/test_rl_env.py -q
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agents.rl import env as E
from agents.rl import features as F
from agents.rl.config import Config

CFG = Config()
P, FMAX = CFG.n_planets, CFG.max_fleets


def make_state(planets, fleets=(), omega=0.0):
    """planets: [(x, y, radius, ships, prod, owner)], fleets: [(owner, x, y, angle, ships)]."""
    pos0 = np.zeros((P, 2), np.float32)
    radius = np.zeros(P, np.float32)
    prod = np.zeros(P, np.int32)
    ships = np.zeros(P, np.int32)
    owner = np.full(P, -1, np.int32)
    exists = np.zeros(P, bool)
    for i, (x, y, r, s, pr, o) in enumerate(planets):
        pos0[i] = (x, y)
        radius[i], ships[i], prod[i], owner[i], exists[i] = r, s, pr, o, True
    d = pos0 - E.CENTER
    orb_r = np.sqrt((d ** 2).sum(-1))
    is_orb = exists & (orb_r + radius < E.ROT_LIMIT)

    f_alive = np.zeros(FMAX, bool)
    f_owner = np.zeros(FMAX, np.int32)
    f_pos = np.zeros((FMAX, 2), np.float32)
    f_angle = np.zeros(FMAX, np.float32)
    f_ships = np.zeros(FMAX, np.int32)
    for i, (o, x, y, a, s) in enumerate(fleets):
        f_alive[i], f_owner[i], f_pos[i], f_angle[i], f_ships[i] = True, o, (x, y), a, s

    return E.EnvState(
        exists=jnp.asarray(exists), pos0=jnp.asarray(pos0),
        radius=jnp.asarray(radius), prod=jnp.asarray(prod),
        orb_r=jnp.asarray(orb_r),
        angle0=jnp.asarray(np.arctan2(d[:, 1], d[:, 0]).astype(np.float32)),
        is_orb=jnp.asarray(is_orb), omega=jnp.float32(omega), t=jnp.int32(0),
        owner=jnp.asarray(owner), ships=jnp.asarray(ships),
        f_alive=jnp.asarray(f_alive), f_owner=jnp.asarray(f_owner),
        f_pos=jnp.asarray(f_pos), f_angle=jnp.asarray(f_angle),
        f_ships=jnp.asarray(f_ships))


def no_moves():
    return E.Moves(send=jnp.zeros((2, P), jnp.int32),
                   angle=jnp.zeros((2, P), jnp.float32))


def launch(player, slot, angle, ships):
    return E.Moves(
        send=jnp.zeros((2, P), jnp.int32).at[player, slot].set(ships),
        angle=jnp.zeros((2, P), jnp.float32).at[player, slot].set(angle))


def run_steps(state, moves, n):
    for _ in range(n):
        state, r, done, info = E.step(state, moves, CFG)
        moves = no_moves()
    return state


def test_fleet_speed_matches_reference():
    for s in [1, 2, 6, 10, 100, 500, 1000, 5000]:
        ref = 1.0 + (6.0 - 1.0) * (math.log(s) / math.log(1000)) ** 1.5
        ref = min(ref, 6.0)
        got = float(E.fleet_speed(jnp.asarray([s]))[0])
        assert got == pytest.approx(ref, abs=1e-5), s


def test_rotation_matches_engine_formula():
    # engine: current_angle = atan2(y0-50, x0-50) + omega*step, radius preserved
    st = make_state([(70.0, 50.0, 1.0, 5, 1, -1),     # orb_r 20 -> rotates
                     (95.0, 50.0, 1.0, 5, 1, -1)],    # orb_r 45+1 < 50 -> rotates too
                    omega=0.04)
    st2 = make_state([(95.0, 6.0, 3.0, 5, 1, -1)], omega=0.04)  # far -> static
    st = run_steps(st, no_moves(), 3)
    pos = E.planet_pos(st, st.t)
    exp = np.array([50 + 20 * math.cos(0.04 * 3), 50 + 20 * math.sin(0.04 * 3)])
    np.testing.assert_allclose(np.asarray(pos[0]), exp, atol=1e-3)
    st2 = run_steps(st2, no_moves(), 3)
    np.testing.assert_allclose(np.asarray(E.planet_pos(st2, st2.t)[0]),
                               [95.0, 6.0], atol=1e-5)


def test_production_owned_only():
    st = make_state([(20.0, 20.0, 1.0, 10, 3, 0), (80.0, 80.0, 1.0, 7, 2, -1)])
    st = run_steps(st, no_moves(), 2)
    assert int(st.ships[0]) == 16      # +3 per tick
    assert int(st.ships[1]) == 7       # neutral: no production


def test_launch_spawns_fleet_and_deducts():
    st = make_state([(20.0, 20.0, 2.0, 10, 1, 0)])
    st2, _, _, _ = E.step(st, launch(0, 0, 0.0, 4), CFG)
    assert int(st2.ships[0]) == 10 - 4 + 1
    assert int(jnp.sum(st2.f_alive)) == 1
    i = int(jnp.argmax(st2.f_alive))
    assert int(st2.f_ships[i]) == 4 and int(st2.f_owner[i]) == 0
    # spawned at radius+0.1 then moved one tick at speed(4)
    speed = float(E.fleet_speed(jnp.asarray([4]))[0])
    assert float(st2.f_pos[i, 0]) == pytest.approx(20.0 + 2.1 + speed, abs=1e-4)
    # over-garrison launch is ignored
    st3, _, _, _ = E.step(st, launch(0, 0, 0.0, 11), CFG)
    assert int(st3.ships[0]) == 11 and int(jnp.sum(st3.f_alive)) == 0


def test_capture_rules():
    def attack_neutral(n_attack, garrison):
        st = make_state([(40.0, 80.0, 1.0, garrison, 0, -1)],
                        fleets=[(0, 30.0, 80.0, 0.0, n_attack)])
        st = run_steps(st, no_moves(), 12)
        return int(st.owner[0]), int(st.ships[0])

    assert attack_neutral(11, 5) == (0, 6)    # capture with surplus 11-5=6
    assert attack_neutral(3, 5) == (-1, 2)    # chip damage, no flip
    assert attack_neutral(5, 5) == (-1, 0)    # exact: garrison 0, NO flip (engine: < 0)


def test_tie_annihilation_and_two_sided_combat():
    # equal opposing fleets arriving the same tick: nothing happens
    st = make_state([(50.0, 85.0, 1.0, 9, 0, -1)],
                    fleets=[(0, 40.0, 85.0, 0.0, 20), (1, 60.0, 85.0, math.pi, 20)])
    st = run_steps(st, no_moves(), 12)
    assert int(st.owner[0]) == -1 and int(st.ships[0]) == 9
    # unequal: difference fights the garrison (30 vs 10 -> 20 vs 9 -> owner 0, 11)
    st = make_state([(50.0, 85.0, 1.0, 9, 0, -1)],
                    fleets=[(0, 40.0, 85.0, 0.0, 30), (1, 60.0, 85.0, math.pi, 10)])
    st = run_steps(st, no_moves(), 12)
    assert int(st.owner[0]) == 0 and int(st.ships[0]) == 20 - 9


def test_reinforcement():
    st = make_state([(40.0, 80.0, 1.0, 5, 0, 0)],
                    fleets=[(0, 30.0, 80.0, 0.0, 7)])
    st = run_steps(st, no_moves(), 12)
    assert int(st.owner[0]) == 0 and int(st.ships[0]) == 12


def test_sun_destroys_fleet():
    st = make_state([], fleets=[(0, 30.0, 50.0, 0.0, 100)])
    st = run_steps(st, no_moves(), 5)
    assert not bool(jnp.any(st.f_alive))


def test_out_of_bounds_removal():
    st = make_state([], fleets=[(0, 95.0, 20.0, 0.0, 1)])  # speed 1, +x
    st = run_steps(st, no_moves(), 5)
    assert bool(jnp.any(st.f_alive))       # x=100 is still in bounds
    st = run_steps(st, no_moves(), 1)
    assert not bool(jnp.any(st.f_alive))   # x=101 is out


def test_shaped_reward_telescopes():
    st = make_state([(20.0, 20.0, 1.0, 10, 3, 0), (80.0, 80.0, 1.0, 10, 1, 1)])
    total, diff0 = 0.0, float(E.scores(st)[0] - E.scores(st)[1])
    for _ in range(5):
        st, r, done, _ = E.step(st, no_moves(), CFG)
        total += float(r)
    diff1 = float(E.scores(st)[0] - E.scores(st)[1])
    assert total == pytest.approx((diff1 - diff0) / CFG.shaping_scale, abs=1e-5)


def test_full_episode_from_real_maps():
    from agents.rl.maps import build_bank
    bank = {k: jnp.asarray(v) for k, v in build_bank(2, P, seed=7).items()}
    st = E.reset(jax.random.PRNGKey(0), bank, CFG)
    assert int(jnp.sum(st.owner == 0)) == 1 and int(jnp.sum(st.owner == 1)) == 1
    assert int(st.ships[jnp.argmax(st.owner == 0)]) == 10

    home_prod = int(st.prod[jnp.argmax(st.owner == 0)])
    step = jax.jit(lambda s: E.step(s, no_moves(), CFG))
    done = False
    for i in range(CFG.episode_steps + 1):
        st, r, done, info = step(st)
        if done:
            break
    assert bool(done) and int(st.t) == CFG.episode_steps
    # with no launches the only dynamics are production on the two home planets
    assert int(info["score0"]) == 10 + home_prod * CFG.episode_steps
    assert int(info["score1"]) == 10 + home_prod * CFG.episode_steps
    assert float(info["win0"]) == 0.0   # symmetric homes -> exact tie


def test_features_and_decode_shapes():
    st = make_state([(20.0, 20.0, 2.0, 30, 3, 0), (80.0, 80.0, 1.0, 10, 1, 1),
                     (70.0, 30.0, 1.5, 8, 2, -1)],
                    fleets=[(1, 60.0, 60.0, math.pi, 25)])
    b = E.to_board(st)
    for seat in (0, 1):
        pf, gf, tmask, smask = F.obs_features(jnp, b, seat, CFG)
        assert pf.shape == (P, F.N_PLANET_FEATS) and gf.shape == (F.N_GLOBAL_FEATS,)
        assert tmask.shape == (P, P + 1) and bool(jnp.all(tmask[:, P]))
        assert np.isfinite(np.asarray(pf)).all() and np.isfinite(np.asarray(gf)).all()
    # seat 0 owns slot 0 (30 ships >= min), seat 1 owns slot 1
    _, _, tm0, sm0 = F.obs_features(jnp, b, 0, CFG)
    assert bool(sm0[0]) and not bool(sm0[1])
    # decode an attack 0 -> 2 at 50%
    tgt = jnp.full((P,), P, jnp.int32).at[0].set(2)
    frac = jnp.ones((P,), jnp.int32)
    send, ang = F.decode(jnp, b, 0, tgt, frac, CFG)
    assert int(send[0]) == 15 and int(jnp.sum(send)) == 15
    expected = math.atan2(30.0 - 20.0, 70.0 - 20.0)
    assert float(ang[0]) == pytest.approx(expected, abs=1e-3)


def test_sun_mask_blocks_through_sun_shots():
    # two planets diametrically opposed across the sun
    st = make_state([(20.0, 50.0, 1.0, 30, 3, 0), (80.0, 50.0, 1.0, 10, 1, -1),
                     (20.0, 80.0, 1.0, 10, 1, -1)])
    b = E.to_board(st)
    _, _, tmask, _ = F.obs_features(jnp, b, 0, CFG)
    assert not bool(tmask[0, 1])   # straight through the sun: masked
    assert bool(tmask[0, 2])       # clear path: allowed
