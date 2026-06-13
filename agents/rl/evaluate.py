"""Sim-to-real check for a trained checkpoint in the real Kaggle engine.

The JAX env skips comets and discretizes actions, so the only score that
matters is win rate inside kaggle_environments. Run this before submitting:

  python -m agents.rl.evaluate artifacts/runs/night1/ckpt_final.npz --games 20

Plays alternating seats against built-in bots, the heuristic agent, and the
three retained RL comparison checkpoints.
"""

import argparse
from pathlib import Path

from kaggle_environments import make

from .main import make_agent


CHECKPOINT_ROOT = Path(__file__).resolve().parent / "checkpoints"


def play_series(agent_fn, opponent, games, seed0):
    wins = losses = draws = errors = 0
    for g in range(games):
        seat = g % 2
        env = make("orbit_wars", configuration={"seed": seed0 + g})
        players = [agent_fn, opponent] if seat == 0 else [opponent, agent_fn]
        env.run(players)
        final = env.steps[-1]
        if final[seat].status != "DONE":
            errors += 1
            continue
        me, opp = final[seat].reward, final[1 - seat].reward
        if me == opp:           # engine gives ties +1/+1, losses -1
            draws += 1
        elif me > opp:
            wins += 1
        else:
            losses += 1
    return wins, losses, draws, errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="path to a training checkpoint .npz")
    ap.add_argument("--games", type=int, default=20, help="games per opponent")
    ap.add_argument("--seed", type=int, default=1000)
    args = ap.parse_args()

    agent_fn = make_agent(args.ckpt, strict=False)
    repo = Path(__file__).resolve().parents[2]
    opponents = [
        ("random (built-in)", "random"),
        ("starter (built-in)", "starter"),
        ("heuristic", str(repo / "agents" / "heuristic" / "main.py")),
    ]
    for run_dir in sorted(CHECKPOINT_ROOT.glob("run*")):
        checkpoints = sorted(run_dir.glob("ckpt_*.npz"))
        if checkpoints:
            path = checkpoints[-1]
            opponents.append(
                (f"RL {run_dir.name} ({path.stem})", make_agent(path, strict=False))
            )

    print(f"checkpoint: {args.ckpt}  |  {args.games} games per opponent, "
          f"alternating seats\n")
    print(f"{'opponent':<28} {'wins':>5} {'losses':>7} {'draws':>6} {'errors':>7} {'winrate':>8}")
    for name, opp in opponents:
        w, l, d, e = play_series(agent_fn, opp, args.games, args.seed)
        n = max(w + l + d, 1)
        print(f"{name:<28} {w:>5} {l:>7} {d:>6} {e:>7} {(w + 0.5 * d) / n:>8.2f}")
    print("\n(errors > 0 means the agent crashed/timed out in the sandbox -- "
          "investigate before submitting)")


if __name__ == "__main__":
    main()
