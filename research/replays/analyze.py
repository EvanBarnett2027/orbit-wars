#!/usr/bin/env python3
"""Enrich Orbit Wars replays with policy-relevant analysis columns.

This script reads the same JSON replays as `research.replays.parse` and emits:

  artifacts/replays/tables/actions_enriched.csv
      Every recorded action with its inferred target, distance, ETA,
      sun-path risk, ship fraction, whether the target changed owner
      soon after, and whether the launching player eventually won.

  artifacts/replays/tables/episode_summaries.csv
      One row per episode with final ship/planet/production counts
      per agent plus how active each player was.

Default usage (from repo root):

    .venv/bin/python -m research.replays.analyze

Replay timing (important):
  In kaggle_environments replays, `replay.steps[N].observation` is the
  state AFTER step N's action was applied -- it is NOT what the agent
  saw when deciding. The decision-time obs for an action recorded at
  step N is `replay.steps[N-1].observation`. This script reads the
  prior step accordingly. `parse_replays.py` does NOT make that
adjustment, so the basic parser's `source_ships` column is the post-launch garrison
  rather than what the agent had to work with -- be aware when joining
  the two tables.

ship_fraction_of_source = ships / source_ships, where source_ships is
read from the decision-time obs (step N-1). For a launch that takes
all of the source planet's garrison this column is 1.0; values strictly
above 1.0 indicate a true oversend that the engine silently dropped
(see `from_planet[5] >= ships` in orbit_wars.py). Filter on
`action_was_legal == 1` to see only launches that the engine actually
applied.

The geometry constants are local so replay analysis remains independent
from either deployable agent.
"""

import argparse
import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "artifacts" / "replays" / "raw"
DEFAULT_OUTPUT = ROOT / "artifacts" / "replays" / "tables"


# ------------------------------------------------------------------
#  Orbit Wars geometry
# ------------------------------------------------------------------

CENTER_X = 50.0
CENTER_Y = 50.0
SUN_RADIUS = 10.0
SUN_SAFETY_BUFFER = 0.35
MAX_FLEET_SPEED = 6.0
MAX_SPEED_SHIPS = 1000.0

# Look this many ETAs forward when checking whether the target changed
# owner soon after launch. 1.5x is generous enough to catch follow-up
# captures from other fleets without bleeding into late-game noise.
OWNER_CHANGE_WINDOW_FACTOR = 1.5


def fleet_speed(ships):
    if ships <= 1:
        return 1.0
    capped = min(float(ships), MAX_SPEED_SHIPS)
    scale = (math.log(capped) / math.log(MAX_SPEED_SHIPS)) ** 1.5
    return 1.0 + (MAX_FLEET_SPEED - 1.0) * min(1.0, scale)


def segment_hits_sun(ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    length_sq = dx * dx + dy * dy
    if length_sq == 0:
        return False
    t = ((CENTER_X - ax) * dx + (CENTER_Y - ay) * dy) / length_sq
    t = max(0.0, min(1.0, t))
    closest_x = ax + t * dx
    closest_y = ay + t * dy
    return math.hypot(closest_x - CENTER_X, closest_y - CENTER_Y) \
        <= SUN_RADIUS + SUN_SAFETY_BUFFER


def infer_target(planets, source_id, sx, sy, angle):
    """Ray-cast from (sx, sy) along `angle`. Return the planet the
    fleet most plausibly hits, or None if no planet lies in the path.

    Heuristic: a planet `would be hit` if its center sits within
    (radius + 1.0) units of the launch ray AND in front of the source.
    Among such planets, pick the one closest along the ray.
    """
    dx_unit = math.cos(angle)
    dy_unit = math.sin(angle)

    best = None
    best_along = float("inf")
    for p in planets:
        if len(p) < 7 or p[0] == source_id:
            continue
        px, py, pr = p[2], p[3], p[4]
        rel_x = px - sx
        rel_y = py - sy
        along = rel_x * dx_unit + rel_y * dy_unit
        if along <= 0:
            continue
        perp_x = rel_x - along * dx_unit
        perp_y = rel_y - along * dy_unit
        perp = math.hypot(perp_x, perp_y)
        if perp <= float(pr) + 1.0 and along < best_along:
            best_along = along
            best = p
    return best


# ------------------------------------------------------------------
#  Replay traversal
# ------------------------------------------------------------------

ACTION_FIELDS = [
    "episode_id",
    "replay_file",
    "seed",
    "step_index",
    "agent_index",
    "agent_name",
    "team_name",
    "player_id",
    "action_index",
    "from_planet_id",
    "angle",
    "ships",
    "source_owner",
    "source_x",
    "source_y",
    "source_radius",
    "source_ships",
    "source_production",
    "source_is_comet",
    "ship_fraction_of_source",
    "action_was_legal",
    "inferred_target_planet_id",
    "target_owner",
    "target_production",
    "target_ships",
    "distance_to_target",
    "estimated_eta_turns",
    "crosses_sun",
    "target_changed_owner_within_n",
    "launcher_eventually_won",
    "angular_velocity",
]

SUMMARY_FIELDS = [
    "episode_id",
    "replay_file",
    "seed",
    "total_steps",
    "comets_observed",
    "p0_name", "p0_reward", "p0_status",
    "p0_final_ships", "p0_final_planets", "p0_final_production",
    "p0_total_actions", "p0_total_ships_launched", "p0_first_action_step",
    "p1_name", "p1_reward", "p1_status",
    "p1_final_ships", "p1_final_planets", "p1_final_production",
    "p1_total_actions", "p1_total_ships_launched", "p1_first_action_step",
]


def _agent_names(replay):
    agents = replay.get("info", {}).get("Agents") or []
    return [a.get("Name", "") if isinstance(a, dict) else "" for a in agents]


def _team_names(replay):
    return [str(t) for t in replay.get("info", {}).get("TeamNames") or []]


def _full_obs(step):
    """Return the first per-agent observation in a step that carries
    a planets array. Some terminal steps drop fields for losers."""
    for ag in step:
        o = ag.get("observation") or {}
        if o.get("planets"):
            return o
    return {}


def enrich_replay(path, action_writer, summary_writer):
    with path.open("r", encoding="utf-8") as f:
        replay = json.load(f)

    info = replay.get("info", {}) or {}
    episode_id = info.get("EpisodeId") or replay.get("id") or path.stem
    seed = info.get("seed")
    names = _agent_names(replay)
    teams = _team_names(replay)
    rewards = replay.get("rewards") or []
    statuses = replay.get("statuses") or []
    steps = replay.get("steps") or []
    n_steps = len(steps)

    # Precompute the canonical full obs at each step so we can read
    # both forward (for target_changed_owner_within_n) and one step
    # backward (the obs the agent ACTUALLY saw when deciding).
    #
    # IMPORTANT: in kaggle_environments replays, replay.steps[N] holds
    # state AFTER step N's action was applied -- it is NOT what the
    # agent saw when deciding. The agent's decision-time view of the
    # world at step N is replay.steps[N-1].observation. Reading the
    # wrong one makes source ship counts (and ship_fraction_of_source)
    # nonsensical.
    full_obs_by_step = [_full_obs(step) for step in steps]
    owner_by_step = [
        {p[0]: p[1] for p in (o.get("planets") or [])}
        for o in full_obs_by_step
    ]

    comet_ids_seen = set()

    # --- per-action rows ------------------------------------------
    for step_idx, step in enumerate(steps):
        for agent_idx, agent_step in enumerate(step):
            actions = agent_step.get("action")
            if not isinstance(actions, list) or not actions:
                continue

            # Use the obs the agent actually saw to decide this action.
            # For step 0 (initial state) there is no prior step; fall
            # back to the same step's obs.
            decision_obs = (
                full_obs_by_step[step_idx - 1]
                if step_idx > 0 and full_obs_by_step[step_idx - 1].get("planets")
                else full_obs_by_step[step_idx]
            )
            if not decision_obs.get("planets"):
                continue

            obs = agent_step.get("observation") or {}
            player = obs.get("player", agent_idx)
            planets = decision_obs["planets"]
            planet_lookup = {p[0]: p for p in planets}
            comet_ids = set(decision_obs.get("comet_planet_ids") or [])
            comet_ids_seen.update(comet_ids)
            angular_velocity = decision_obs.get("angular_velocity", "")

            for action_idx, action in enumerate(actions):
                if not isinstance(action, list) or len(action) < 3:
                    continue
                from_id = action[0]
                try:
                    angle = float(action[1])
                    ships = int(action[2])
                except (TypeError, ValueError):
                    continue

                source = planet_lookup.get(from_id)
                if source is None:
                    continue
                sx, sy = source[2], source[3]
                source_ships = int(source[5])

                target = infer_target(planets, from_id, sx, sy, angle)
                if target is None:
                    tid = towner = tprod = tships = ""
                    distance = eta = ""
                    crosses = ""
                    changed = ""
                else:
                    tid, towner = target[0], target[1]
                    tx, ty = target[2], target[3]
                    tships, tprod = target[5], target[6]
                    distance = math.hypot(tx - sx, ty - sy)
                    speed = fleet_speed(ships)
                    eta = distance / speed if speed > 0 else float("inf")
                    crosses = int(segment_hits_sun(sx, sy, tx, ty))

                    window = max(1, int(math.ceil(OWNER_CHANGE_WINDOW_FACTOR * eta)))
                    changed = 0
                    for k in range(1, window + 1):
                        if step_idx + k >= n_steps:
                            break
                        future_owner = owner_by_step[step_idx + k].get(tid)
                        if future_owner is not None and future_owner != towner:
                            changed = 1
                            break

                eventual_reward = rewards[agent_idx] if agent_idx < len(rewards) else None
                launcher_won = int(eventual_reward is not None and eventual_reward > 0)

                action_writer.writerow({
                    "episode_id": episode_id,
                    "replay_file": path.name,
                    "seed": seed if seed is not None else "",
                    "step_index": step_idx,
                    "agent_index": agent_idx,
                    "agent_name": names[agent_idx] if agent_idx < len(names) else "",
                    "team_name":  teams[agent_idx] if agent_idx < len(teams) else "",
                    "player_id":  player,
                    "action_index": action_idx,
                    "from_planet_id": from_id,
                    "angle": f"{angle:.6f}",
                    "ships": ships,
                    "source_owner":      source[1],
                    "source_x":          f"{sx:.4f}",
                    "source_y":          f"{sy:.4f}",
                    "source_radius":     source[4],
                    "source_ships":      source_ships,
                    "source_production": source[6],
                    "source_is_comet":   int(from_id in comet_ids),
                    "ship_fraction_of_source":
                        f"{ships / source_ships:.4f}" if source_ships > 0 else "",
                    "action_was_legal": int(0 < ships <= source_ships),
                    "inferred_target_planet_id": tid,
                    "target_owner":      towner,
                    "target_production": tprod,
                    "target_ships":      tships,
                    "distance_to_target":
                        f"{distance:.4f}" if isinstance(distance, float) else distance,
                    "estimated_eta_turns":
                        f"{eta:.4f}" if isinstance(eta, float) else eta,
                    "crosses_sun":                   crosses,
                    "target_changed_owner_within_n": changed,
                    "launcher_eventually_won":       launcher_won,
                    "angular_velocity":              angular_velocity,
                })

    # --- episode summary row --------------------------------------
    last_obs = {}
    for step in reversed(steps):
        last_obs = _full_obs(step)
        if last_obs:
            break

    summary = {
        "episode_id": episode_id,
        "replay_file": path.name,
        "seed": seed if seed is not None else "",
        "total_steps": n_steps,
        "comets_observed": len(comet_ids_seen),
    }

    n_agents = max(2, len(rewards))
    for agent_idx in range(min(2, n_agents)):
        own_planets = [
            p for p in (last_obs.get("planets") or [])
            if len(p) > 6 and p[1] == agent_idx
        ]
        own_fleets = [
            f for f in (last_obs.get("fleets") or [])
            if len(f) > 6 and f[1] == agent_idx
        ]
        total_actions = 0
        total_ships_launched = 0
        first_action_step = ""
        for step_idx, step in enumerate(steps):
            if agent_idx >= len(step):
                continue
            acts = step[agent_idx].get("action")
            if not isinstance(acts, list):
                continue
            launched_this_step = 0
            for a in acts:
                if isinstance(a, list) and len(a) >= 3:
                    try:
                        launched_this_step += int(a[2])
                        total_actions += 1
                    except (TypeError, ValueError):
                        pass
            total_ships_launched += launched_this_step
            if launched_this_step and first_action_step == "":
                first_action_step = step_idx

        prefix = f"p{agent_idx}_"
        summary[prefix + "name"]   = names[agent_idx]   if agent_idx < len(names) else ""
        summary[prefix + "reward"] = rewards[agent_idx] if agent_idx < len(rewards) else ""
        summary[prefix + "status"] = statuses[agent_idx] if agent_idx < len(statuses) else ""
        summary[prefix + "final_ships"] = (
            sum(int(p[5]) for p in own_planets)
            + sum(int(f[6]) for f in own_fleets)
        )
        summary[prefix + "final_planets"]    = len(own_planets)
        summary[prefix + "final_production"] = sum(int(p[6]) for p in own_planets)
        summary[prefix + "total_actions"]    = total_actions
        summary[prefix + "total_ships_launched"] = total_ships_launched
        summary[prefix + "first_action_step"]    = first_action_step

    summary_writer.writerow(summary)


# ------------------------------------------------------------------
#  CLI
# ------------------------------------------------------------------

def _resolve_paths(inputs):
    out = []
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            out.extend(sorted(p.glob("*.json")))
        elif p.is_file():
            out.append(p)
        else:
            raise FileNotFoundError(p)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("inputs", nargs="*", default=[str(DEFAULT_INPUT)],
                    help="Replay JSON files or directories containing them.")
    ap.add_argument("-o", "--output-dir", default=str(DEFAULT_OUTPUT),
                    help="Where to write the two output CSVs.")
    args = ap.parse_args()

    paths = _resolve_paths(args.inputs)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    actions_path = out_dir / "actions_enriched.csv"
    summary_path = out_dir / "episode_summaries.csv"

    n_action_rows = 0
    with actions_path.open("w", encoding="utf-8", newline="") as af, \
         summary_path.open("w", encoding="utf-8", newline="") as sf:
        action_writer = csv.DictWriter(af, fieldnames=ACTION_FIELDS, extrasaction="ignore")
        summary_writer = csv.DictWriter(sf, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        action_writer.writeheader()
        summary_writer.writeheader()

        for path in paths:
            before = n_action_rows
            counter = [0]

            class _Counted:
                def writerow(self, row):
                    counter[0] += 1
                    action_writer.writerow(row)
            enrich_replay(path, _Counted(), summary_writer)
            n_action_rows += counter[0]
            print(f"  {path.name}: {counter[0]} action rows")

    print()
    print(f"Wrote {n_action_rows} action rows to {actions_path}")
    print(f"Wrote {len(paths)} episode rows to {summary_path}")


if __name__ == "__main__":
    main()
