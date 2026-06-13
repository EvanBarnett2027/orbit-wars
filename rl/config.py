"""All knobs in one place.

Sizes (N_PLANETS, MAX_FLEETS, ...) are baked into compiled JAX shapes;
training hyperparameters are PPO-standard values that should not need
tuning for a first run.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Config:
    # --- environment (fixed array shapes) ---
    n_planets: int = 40          # max real planets the generator produces
    max_fleets: int = 256        # fleet slots per game (launches drop when full)
    episode_steps: int = 498     # matches engine: done when step >= episodeSteps - 2
    fractions: tuple = (0.25, 0.5, 1.0)   # send-fraction action choices
    min_source_ships: int = 4    # need >= this garrison before attacking (25% of 4 = 1 ship)
    eta_buckets: tuple = (6.0, 16.0, 40.0)  # incoming-fleet arrival-time bins (turns)

    # --- reward ---
    shaping_scale: float = 300.0  # per-step reward = delta(ship diff) / this
    win_bonus: float = 1.0

    # --- PPO ---
    num_envs: int = 4096
    rollout_steps: int = 128
    num_epochs: int = 4
    num_minibatches: int = 8
    lr: float = 2.5e-4
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.008
    max_grad_norm: float = 0.5

    # --- self-play opponent pool ---
    # Envs are split into `num_groups` contiguous blocks. Block 0's opponent is
    # the live network (pure self-play); blocks 1..n-1 play frozen snapshots,
    # refreshed round-robin every `snapshot_every` updates.
    num_groups: int = 4
    snapshot_every: int = 50

    # --- network ---
    d_planet: int = 96           # per-planet embedding width
    d_context: int = 192         # pooled board-context width
    d_attn: int = 64             # pointer-head query/key width

    # --- run control ---
    num_updates: int = 2000      # ~2000 * 4096 * 128 = ~1.05B env steps
    log_every: int = 1
    ckpt_every: int = 25
    num_maps: int = 4096         # size of the pre-generated map bank
    seed: int = 0


def gpu() -> Config:
    return Config()


def smoke() -> Config:
    """Tiny everything: verifies the full pipeline on a laptop CPU in ~2 min."""
    return Config(
        num_envs=32,
        rollout_steps=32,
        num_minibatches=4,
        num_updates=3,
        num_maps=64,
        ckpt_every=2,
        snapshot_every=2,
    )
