"""Run a single seeded match between two agents and return a summary.

Usage as a library:
    from research.run_match import run_match
    res = run_match("agent/main.py", "research/opponents/production_weighted.py", seed=42)

Usage from the shell:
    python research/run_match.py --agent-a agent/main.py \
                                 --agent-b research/opponents/production_weighted.py \
                                 --seed 42

The returned summary feeds run_tournament.py.
"""

import argparse
import json
from pathlib import Path

from kaggle_environments import make


# The Kaggle env sets the agent's status to one of these strings on failure.
STATUS_INVALID = "INVALID"
STATUS_TIMEOUT = "TIMEOUT"
STATUS_ERROR = "ERROR"


def _ship_total(obs, player_id):
    """Sum ships on owned planets + ships in owned fleets."""
    total = 0
    for p in obs.get("planets") or []:
        if len(p) > 6 and p[1] == player_id:
            total += int(p[5])
    for f in obs.get("fleets") or []:
        if len(f) > 6 and f[1] == player_id:
            total += int(f[6])
    return total


def _final_observation(env):
    """Walk back to the last step that still has a planets array. The
    terminal step often drops fields once an agent goes INACTIVE."""
    for step in reversed(env.steps):
        for agent_step in step:
            obs = agent_step.get("observation") or {}
            if obs.get("planets"):
                return obs
    return {}


def run_match(agent_a, agent_b, seed, save_replay_path=None):
    env = make("orbit_wars", configuration={"seed": int(seed)}, debug=False)
    env.run([agent_a, agent_b])
    final = env.steps[-1]

    obs = _final_observation(env)
    ships = [_ship_total(obs, pid) for pid in (0, 1)]
    statuses = [s.status for s in final]
    rewards = [s.reward for s in final]

    if save_replay_path is not None:
        path = Path(save_replay_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(env.toJSON())

    return {
        "seed": int(seed),
        "rewards": rewards,
        "statuses": statuses,
        "steps": len(env.steps),
        "ships_by_player": ships,
        "illegal_actions": [int(s == STATUS_INVALID) for s in statuses],
        "timeouts":        [int(s == STATUS_TIMEOUT) for s in statuses],
        "errors":          [int(s == STATUS_ERROR)   for s in statuses],
    }


def _cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent-a", required=True)
    ap.add_argument("--agent-b", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--save-replay", default=None)
    args = ap.parse_args()
    print(json.dumps(
        run_match(args.agent_a, args.agent_b, args.seed, args.save_replay),
        indent=2,
    ))


if __name__ == "__main__":
    _cli()
