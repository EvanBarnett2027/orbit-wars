"""Pre-generate a bank of boards with the REAL Kaggle map generator.

Training then samples boards from this bank, so the map distribution is
identical to the competition's by construction -- no risk of the policy
overfitting to a homemade generator. The bank is a single .npz of padded
arrays (a few MB), loaded onto the GPU once.

Usage:  python -m agents.rl.maps --num 4096 --out agents/rl/maps.npz
"""

import argparse
import random

import numpy as np

from .config import Config


def build_bank(num_maps: int, n_slots: int, seed: int = 1234) -> dict:
    from kaggle_environments.envs.orbit_wars.orbit_wars import generate_planets

    pos = np.zeros((num_maps, n_slots, 2), np.float32)
    radius = np.zeros((num_maps, n_slots), np.float32)
    ships = np.zeros((num_maps, n_slots), np.int32)
    prod = np.zeros((num_maps, n_slots), np.int32)
    n_planets = np.zeros((num_maps,), np.int32)

    for m in range(num_maps):
        # Planet rows are [id, owner, x, y, radius, ships, production].
        planets = generate_planets(random.Random(seed + m))
        n = min(len(planets), n_slots)
        n -= n % 4  # keep whole symmetric groups only
        for i in range(n):
            _, _, x, y, r, s, p = planets[i]
            pos[m, i] = (x, y)
            radius[m, i] = r
            ships[m, i] = s
            prod[m, i] = p
        n_planets[m] = n

    return {"pos": pos, "radius": radius, "ships": ships, "prod": prod,
            "n_planets": n_planets}


def load_or_build(path: str, cfg: Config) -> dict:
    import os

    if os.path.exists(path):
        with np.load(path) as z:
            bank = {k: z[k] for k in z.files}
        if bank["pos"].shape[0] >= cfg.num_maps:
            return bank
        print(f"map bank at {path} too small, regenerating...")
    print(f"generating {cfg.num_maps} maps with the Kaggle generator...")
    bank = build_bank(cfg.num_maps, cfg.n_planets)
    np.savez_compressed(path, **bank)
    print(f"saved {path}")
    return bank


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--num", type=int, default=4096)
    ap.add_argument("--out", default="agents/rl/maps.npz")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    bank = build_bank(args.num, Config().n_planets, args.seed)
    np.savez_compressed(args.out, **bank)
    counts = bank["n_planets"]
    print(f"saved {args.out}: {args.num} maps, "
          f"planets min/mean/max = {counts.min()}/{counts.mean():.1f}/{counts.max()}")
