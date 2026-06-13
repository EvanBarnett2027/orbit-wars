"""PPO self-play training, PureJaxRL-style: env, network, and PPO all live
inside one jit-compiled function, so the GPU never waits on Python.

Run:
  python -m rl.train --smoke                 # 2-minute CPU pipeline check
  python -m rl.train --run-dir runs/night1   # the real thing (GPU)

Seat convention: the learner always plays seat 0; seat 1 is the opponent.
Envs are split into `cfg.num_groups` contiguous blocks -- block 0's opponent
is the live network (self-play mirror), the rest play frozen snapshots
refreshed round-robin every `cfg.snapshot_every` updates. Observations are
seat-canonicalized (features.py), so one network plays both seats.
"""

import argparse
import json
import os
import time
from dataclasses import replace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import env as E
from . import features as F
from . import network as N
from .config import Config, gpu, smoke
from .maps import load_or_build


class Transition(NamedTuple):
    pf: jnp.ndarray      # (E,P,17) planet features        (seat-0 view)
    gf: jnp.ndarray      # (E,8)    global features
    tmask: jnp.ndarray   # (E,P,P+1) target legality mask
    smask: jnp.ndarray   # (E,P)    "this planet may act" mask
    tgt: jnp.ndarray     # (E,P)    sampled target slot (P = hold)
    frac: jnp.ndarray    # (E,P)    sampled send-fraction index
    logp: jnp.ndarray    # (E,)     joint log-prob of the action
    value: jnp.ndarray   # (E,)
    reward: jnp.ndarray  # (E,)     seat-0 shaped reward
    done: jnp.ndarray    # (E,) bool
    win0: jnp.ndarray    # (E,)     sign(score0-score1); read at done


class TrainState(NamedTuple):
    params: dict
    opt_state: tuple
    snaps: dict          # frozen opponents, stacked leading dim (G-1, ...)
    env_state: E.EnvState
    rng: jnp.ndarray


def joint_logp_entropy(tl, fl, tmask, smask, tgt, frac, n_planets):
    """Factored-action log-prob and entropy, masked to acting planets.

    The fraction head only "counts" when the target is not hold -- the
    action is (target, fraction-if-attacking).
    """
    lpt = jax.nn.log_softmax(N.mask_logits(jnp, tl, tmask), axis=-1)
    lpf = jax.nn.log_softmax(fl, axis=-1)
    lp_t = jnp.take_along_axis(lpt, tgt[..., None], axis=-1)[..., 0]
    lp_f = jnp.take_along_axis(lpf, frac[..., None], axis=-1)[..., 0]
    attack = (tgt < n_planets).astype(jnp.float32)
    logp = jnp.sum((lp_t + attack * lp_f) * smask, axis=-1)

    pt = jnp.exp(lpt)
    ent_t = -jnp.sum(pt * lpt, axis=-1)
    ent_f = -jnp.sum(jnp.exp(lpf) * lpf, axis=-1)
    ent_i = ent_t + (1.0 - pt[..., n_planets]) * ent_f
    ent_sum = jnp.sum(ent_i * smask, axis=-1)
    n_src = jnp.sum(smask, axis=-1)
    return logp, ent_sum, n_src


def sample_actions(rng, params, pf, gf, tmask, smask, n_planets):
    tl, fl, v = N.apply(params, jnp, pf, gf)
    kt, kf = jax.random.split(rng)
    tgt = jax.random.categorical(kt, N.mask_logits(jnp, tl, tmask), axis=-1)
    frac = jax.random.categorical(kf, fl, axis=-1)
    tgt = jnp.where(smask, tgt, n_planets)
    logp, _, _ = joint_logp_entropy(tl, fl, tmask, smask, tgt, frac, n_planets)
    return tgt, frac, logp, v


def make_train(cfg: Config, bank: dict):
    bank = {k: jnp.asarray(v) for k, v in bank.items()}
    P, G, T = cfg.n_planets, cfg.num_groups, cfg.rollout_steps
    assert cfg.num_envs % G == 0
    EG = cfg.num_envs // G
    B = cfg.num_envs * T
    MB = B // cfg.num_minibatches

    tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm),
                     optax.adam(cfg.lr, eps=1e-5))

    reset1 = lambda k: E.reset(k, bank, cfg)
    feats0 = lambda b: F.obs_features(jnp, b, 0, cfg)
    feats1 = lambda b: F.obs_features(jnp, b, 1, cfg)
    dec0 = lambda b, t, f: F.decode(jnp, b, 0, t, f, cfg)
    dec1 = lambda b, t, f: F.decode(jnp, b, 1, t, f, cfg)

    def init(rng) -> TrainState:
        kp, ke, kr = jax.random.split(rng, 3)
        params = N.init_params(kp, cfg)
        snaps = jax.tree.map(lambda x: jnp.stack([x] * (G - 1)), params)
        env_state = jax.vmap(reset1)(jax.random.split(ke, cfg.num_envs))
        return TrainState(params, tx.init(params), snaps, env_state, kr)

    def _train_step(ts: TrainState):
        params = ts.params
        stacked = jax.tree.map(lambda l, s: jnp.concatenate([l[None], s], 0),
                               params, ts.snaps)   # (G, ...) opponents

        # ---------------- rollout -----------------------------------------
        def rstep(carry, _):
            env_state, rng = carry
            board = jax.vmap(E.to_board)(env_state)
            pf0, gf0, tm0, sm0 = jax.vmap(feats0)(board)
            pf1, gf1, tm1, sm1 = jax.vmap(feats1)(board)

            rng, k0, k1, kr = jax.random.split(rng, 4)
            tgt0, frac0, logp0, v0 = sample_actions(
                k0, params, pf0, gf0, tm0, sm0, P)

            grp = lambda x: x.reshape((G, EG) + x.shape[1:])
            def opp_sample(k, p, pf, gf, tm, sm):
                t_, f_, _, _ = sample_actions(k, p, pf, gf, tm, sm, P)
                return t_, f_
            tgt1, frac1 = jax.vmap(opp_sample)(
                jax.random.split(k1, G), stacked,
                grp(pf1), grp(gf1), grp(tm1), grp(sm1))
            tgt1 = tgt1.reshape((G * EG,) + tgt1.shape[2:])
            frac1 = frac1.reshape((G * EG,) + frac1.shape[2:])

            send0, ang0 = jax.vmap(dec0)(board, tgt0, frac0)
            send1, ang1 = jax.vmap(dec1)(board, tgt1, frac1)
            moves = E.Moves(send=jnp.stack([send0, send1], axis=1),
                            angle=jnp.stack([ang0, ang1], axis=1))
            env_state, r0, done, info = jax.vmap(
                lambda s, m: E.step(s, m, cfg))(env_state, moves)

            fresh = jax.vmap(reset1)(jax.random.split(kr, cfg.num_envs))
            env_state = jax.tree.map(
                lambda new, old: jnp.where(
                    done.reshape((-1,) + (1,) * (old.ndim - 1)), new, old),
                fresh, env_state)

            tr = Transition(pf0, gf0, tm0, sm0, tgt0, frac0, logp0, v0,
                            r0, done, info["win0"])
            return (env_state, rng), tr

        (env_state, rng), traj = jax.lax.scan(
            rstep, (ts.env_state, ts.rng), None, T)

        # ---------------- GAE ---------------------------------------------
        board = jax.vmap(E.to_board)(env_state)
        pf0, gf0, _, _ = jax.vmap(feats0)(board)
        _, _, last_v = N.apply(params, jnp, pf0, gf0)

        def gae_step(carry, tr):
            adv_next, v_next = carry
            nonterm = 1.0 - tr.done.astype(jnp.float32)
            delta = tr.reward + cfg.gamma * v_next * nonterm - tr.value
            adv = delta + cfg.gamma * cfg.gae_lambda * nonterm * adv_next
            return (adv, tr.value), adv

        _, advs = jax.lax.scan(gae_step, (jnp.zeros_like(last_v), last_v),
                               traj, reverse=True)
        returns = advs + traj.value

        # ---------------- PPO epochs ---------------------------------------
        flat = jax.tree.map(lambda x: x.reshape((B,) + x.shape[2:]),
                            (traj, advs, returns))

        def epoch(carry, _):
            params, opt_state, rng = carry
            rng, kp = jax.random.split(rng)
            idx = jax.random.permutation(kp, B).reshape(cfg.num_minibatches, MB)

            def mb_step(carry, mb_idx):
                params, opt_state = carry
                tr, adv, ret = jax.tree.map(lambda x: x[mb_idx], flat)
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                def loss_fn(p):
                    tl, fl, v = N.apply(p, jnp, tr.pf, tr.gf)
                    logp, ent_sum, n_src = joint_logp_entropy(
                        tl, fl, tr.tmask, tr.smask, tr.tgt, tr.frac, P)
                    ratio = jnp.exp(logp - tr.logp)
                    pg = -jnp.mean(jnp.minimum(
                        ratio * adv,
                        jnp.clip(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv))
                    vloss = 0.5 * jnp.mean((v - ret) ** 2)
                    ent = jnp.sum(ent_sum) / jnp.maximum(jnp.sum(n_src), 1.0)
                    kl = jnp.mean(tr.logp - logp)
                    loss = pg + cfg.vf_coef * vloss - cfg.ent_coef * ent
                    return loss, (pg, vloss, ent, kl)

                (loss, aux), grads = jax.value_and_grad(
                    loss_fn, has_aux=True)(params)
                updates, opt_state = tx.update(grads, opt_state, params)
                params = optax.apply_updates(params, updates)
                return (params, opt_state), (loss, *aux)

            (params, opt_state), aux = jax.lax.scan(mb_step, (params, opt_state), idx)
            return (params, opt_state, rng), jax.tree.map(jnp.mean, aux)

        (params, opt_state, rng), aux = jax.lax.scan(
            epoch, (params, ts.opt_state, rng), None, cfg.num_epochs)
        loss, pg, vloss, ent, kl = jax.tree.map(jnp.mean, aux)

        # ---------------- metrics ------------------------------------------
        group = jnp.arange(cfg.num_envs) // EG
        def winrate(env_mask):
            m = traj.done & env_mask[None, :]
            n = jnp.sum(m)
            wins = jnp.sum((traj.win0 > 0) & m) + 0.5 * jnp.sum((traj.win0 == 0) & m)
            return wins / jnp.maximum(n, 1), n

        wr_self, n_self = winrate(group == 0)
        wr_snap, n_snap = winrate(group > 0)
        metrics = {
            "loss": loss, "pg_loss": pg, "v_loss": vloss, "entropy": ent,
            "approx_kl": kl, "winrate_selfplay": wr_self,
            "winrate_vs_snapshots": wr_snap,
            "episodes": n_self + n_snap, "mean_reward": jnp.mean(traj.reward),
        }
        return TrainState(params, opt_state, ts.snaps, env_state, rng), metrics

    train_step = jax.jit(_train_step, donate_argnums=0)

    def refresh_snaps(ts: TrainState, k: int) -> TrainState:
        snaps = jax.tree.map(lambda s, p: s.at[k].set(p), ts.snaps, ts.params)
        return ts._replace(snaps=snaps)

    return init, train_step, refresh_snaps


def save_ckpt(path: str, params) -> None:
    np.savez(path, **{k: np.asarray(v) for k, v in params.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="tiny CPU run that verifies the whole pipeline")
    ap.add_argument("--run-dir", default="runs/dev")
    ap.add_argument("--updates", type=int, default=None)
    ap.add_argument("--num-envs", type=int, default=None)
    ap.add_argument("--maps", default=os.path.join(os.path.dirname(__file__), "maps.npz"))
    ap.add_argument("--lr", type=float, default=None,
                    help="override learning rate (use ~1e-4 or lower when "
                         "resuming with --init-from: a fresh Adam state takes "
                         "large first steps that can wreck a trained policy)")
    ap.add_argument("--init-from", default=None, metavar="CKPT",
                    help="warm-start network weights from a checkpoint .npz "
                         "(fresh optimizer/envs; use after a spot interruption)")
    args = ap.parse_args()

    cfg = smoke() if args.smoke else gpu()
    if args.updates:
        cfg = replace(cfg, num_updates=args.updates)
    if args.num_envs:
        cfg = replace(cfg, num_envs=args.num_envs)
    if args.lr:
        cfg = replace(cfg, lr=args.lr)

    os.makedirs(args.run_dir, exist_ok=True)
    bank = load_or_build(args.maps, cfg)
    print(f"jax devices: {jax.devices()}")
    print(f"config: envs={cfg.num_envs} rollout={cfg.rollout_steps} "
          f"updates={cfg.num_updates} "
          f"(~{cfg.num_envs * cfg.rollout_steps * cfg.num_updates / 1e6:.0f}M env steps)")

    init, train_step, refresh_snaps = make_train(cfg, bank)
    ts = init(jax.random.PRNGKey(cfg.seed))
    if args.init_from:
        with np.load(args.init_from) as z:
            params = {k: jnp.asarray(z[k]) for k in z.files}
        snaps = jax.tree.map(lambda x: jnp.stack([x] * (cfg.num_groups - 1)), params)
        ts = ts._replace(params=params, snaps=snaps)
        print(f"warm-started weights from {args.init_from}")

    metrics_path = os.path.join(args.run_dir, "metrics.jsonl")
    steps_per_update = cfg.num_envs * cfg.rollout_steps
    t0 = time.time()
    for u in range(1, cfg.num_updates + 1):
        if u > 1 and (u - 1) % cfg.snapshot_every == 0:
            k = ((u - 1) // cfg.snapshot_every - 1) % (cfg.num_groups - 1)
            ts = refresh_snaps(ts, k)

        ts, m = train_step(ts)
        m = {k_: float(v) for k_, v in m.items()}   # blocks until GPU done
        m["update"] = u
        m["env_steps"] = u * steps_per_update
        m["sps"] = u * steps_per_update / (time.time() - t0)

        if u % cfg.log_every == 0:
            print(f"upd {u:5d} | steps {m['env_steps']/1e6:8.1f}M | "
                  f"sps {m['sps']/1e3:7.0f}k | ent {m['entropy']:.3f} | "
                  f"vloss {m['v_loss']:.4f} | kl {m['approx_kl']:.4f} | "
                  f"wr_snap {m['winrate_vs_snapshots']:.3f} | "
                  f"eps {int(m['episodes'])}")
            with open(metrics_path, "a") as f:
                f.write(json.dumps(m) + "\n")

        if u % cfg.ckpt_every == 0 or u == cfg.num_updates:
            save_ckpt(os.path.join(args.run_dir, f"ckpt_{u:05d}.npz"), ts.params)

    save_ckpt(os.path.join(args.run_dir, "ckpt_final.npz"), ts.params)
    print(f"done in {(time.time() - t0)/60:.1f} min. "
          f"final checkpoint: {args.run_dir}/ckpt_final.npz")

    if args.smoke:
        assert all(np.isfinite(v) for k_, v in m.items()), m
        print("SMOKE PASS: env, featurization, network, PPO, checkpointing all ran.")


if __name__ == "__main__":
    main()
