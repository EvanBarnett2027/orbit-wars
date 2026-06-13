#!/usr/bin/env python3
"""
Convert Orbit Wars replay JSON files into flat CSV tables.

Default usage:
    python -m research.replays.parse

This reads artifacts/replays/raw and writes flat CSVs to
artifacts/replays/tables.
"""

import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "artifacts" / "replays" / "raw"
DEFAULT_OUTPUT = ROOT / "artifacts" / "replays" / "tables"


PLAYER_TURN_FIELDS = [
    "episode_id",
    "replay_file",
    "seed",
    "step_index",
    "obs_step",
    "agent_index",
    "agent_name",
    "team_name",
    "player_id",
    "status",
    "reward",
    "eventual_reward",
    "eventual_status",
    "action_count",
    "ships_launched",
    "owned_planets",
    "owned_production",
    "owned_planet_ships",
    "owned_fleets",
    "owned_fleet_ships",
    "enemy_planets",
    "enemy_production",
    "enemy_planet_ships",
    "enemy_fleets",
    "enemy_fleet_ships",
    "neutral_planets",
    "neutral_ships",
    "total_planets",
    "total_fleets",
    "comet_count",
    "owned_comets",
    "enemy_comets",
    "neutral_comets",
    "angular_velocity",
    "remaining_overage_time",
    "next_fleet_id",
]


ACTION_FIELDS = [
    "episode_id",
    "replay_file",
    "seed",
    "step_index",
    "obs_step",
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
    "angular_velocity",
    "remaining_overage_time",
]


def scalar(value):
    return "" if value is None else value


def as_int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def observation_for(agent_step):
    return agent_step.get("observation") or {}


def action_list(agent_step):
    action = agent_step.get("action")
    return action if isinstance(action, list) else []


def agent_names(replay):
    agents = replay.get("info", {}).get("Agents") or []
    names = []
    for agent in agents:
        if isinstance(agent, dict):
            names.append(agent.get("Name") or "")
        else:
            names.append("")
    return names


def team_names(replay):
    teams = replay.get("info", {}).get("TeamNames") or []
    return [str(team) for team in teams]


def summarize_observation(obs, player):
    planets = obs.get("planets") or []
    fleets = obs.get("fleets") or []
    comet_ids = set(obs.get("comet_planet_ids") or [])

    owned_planets = [planet for planet in planets if len(planet) > 6 and planet[1] == player]
    enemy_planets = [
        planet
        for planet in planets
        if len(planet) > 6 and planet[1] not in (-1, player)
    ]
    neutral_planets = [planet for planet in planets if len(planet) > 6 and planet[1] == -1]

    owned_fleets = [fleet for fleet in fleets if len(fleet) > 6 and fleet[1] == player]
    enemy_fleets = [
        fleet
        for fleet in fleets
        if len(fleet) > 6 and fleet[1] not in (-1, player)
    ]

    comet_planets = [planet for planet in planets if len(planet) > 6 and planet[0] in comet_ids]
    owned_comets = [planet for planet in comet_planets if planet[1] == player]
    enemy_comets = [planet for planet in comet_planets if planet[1] not in (-1, player)]
    neutral_comets = [planet for planet in comet_planets if planet[1] == -1]

    return {
        "owned_planets": len(owned_planets),
        "owned_production": sum(as_int(planet[6]) for planet in owned_planets),
        "owned_planet_ships": sum(as_int(planet[5]) for planet in owned_planets),
        "owned_fleets": len(owned_fleets),
        "owned_fleet_ships": sum(as_int(fleet[6]) for fleet in owned_fleets),
        "enemy_planets": len(enemy_planets),
        "enemy_production": sum(as_int(planet[6]) for planet in enemy_planets),
        "enemy_planet_ships": sum(as_int(planet[5]) for planet in enemy_planets),
        "enemy_fleets": len(enemy_fleets),
        "enemy_fleet_ships": sum(as_int(fleet[6]) for fleet in enemy_fleets),
        "neutral_planets": len(neutral_planets),
        "neutral_ships": sum(as_int(planet[5]) for planet in neutral_planets),
        "total_planets": len(planets),
        "total_fleets": len(fleets),
        "comet_count": len(comet_ids),
        "owned_comets": len(owned_comets),
        "enemy_comets": len(enemy_comets),
        "neutral_comets": len(neutral_comets),
    }


def source_planet_fields(obs, from_planet_id):
    planets = obs.get("planets") or []
    comet_ids = set(obs.get("comet_planet_ids") or [])

    for planet in planets:
        if len(planet) > 6 and planet[0] == from_planet_id:
            return {
                "source_owner": planet[1],
                "source_x": planet[2],
                "source_y": planet[3],
                "source_radius": planet[4],
                "source_ships": planet[5],
                "source_production": planet[6],
                "source_is_comet": int(planet[0] in comet_ids),
            }

    return {
        "source_owner": "",
        "source_x": "",
        "source_y": "",
        "source_radius": "",
        "source_ships": "",
        "source_production": "",
        "source_is_comet": "",
    }


def parse_replay(path):
    with path.open("r", encoding="utf-8") as replay_file:
        replay = json.load(replay_file)

    episode_id = replay.get("info", {}).get("EpisodeId") or replay.get("id") or path.stem
    seed = replay.get("info", {}).get("seed")
    rewards = replay.get("rewards") or []
    statuses = replay.get("statuses") or []
    names = agent_names(replay)
    teams = team_names(replay)

    turn_rows = []
    action_rows = []

    for step_index, step in enumerate(replay.get("steps") or []):
        for agent_index, agent_step in enumerate(step):
            obs = observation_for(agent_step)
            player = obs.get("player", agent_index)
            actions = action_list(agent_step)
            summary = summarize_observation(obs, player)

            base = {
                "episode_id": episode_id,
                "replay_file": path.name,
                "seed": seed,
                "step_index": step_index,
                "obs_step": obs.get("step", step_index),
                "agent_index": agent_index,
                "agent_name": names[agent_index] if agent_index < len(names) else "",
                "team_name": teams[agent_index] if agent_index < len(teams) else "",
                "player_id": player,
                "status": agent_step.get("status", ""),
                "reward": scalar(agent_step.get("reward")),
                "eventual_reward": rewards[agent_index] if agent_index < len(rewards) else "",
                "eventual_status": statuses[agent_index] if agent_index < len(statuses) else "",
                "action_count": len(actions),
                "ships_launched": sum(as_int(action[2]) for action in actions if len(action) > 2),
                "angular_velocity": obs.get("angular_velocity", ""),
                "remaining_overage_time": obs.get("remainingOverageTime", ""),
                "next_fleet_id": obs.get("next_fleet_id", ""),
            }

            row = dict(base)
            row.update(summary)
            turn_rows.append(row)

            for action_index, action in enumerate(actions):
                from_planet_id = action[0] if len(action) > 0 else ""
                action_row = {
                    "episode_id": episode_id,
                    "replay_file": path.name,
                    "seed": seed,
                    "step_index": step_index,
                    "obs_step": obs.get("step", step_index),
                    "agent_index": agent_index,
                    "agent_name": names[agent_index] if agent_index < len(names) else "",
                    "team_name": teams[agent_index] if agent_index < len(teams) else "",
                    "player_id": player,
                    "action_index": action_index,
                    "from_planet_id": from_planet_id,
                    "angle": action[1] if len(action) > 1 else "",
                    "ships": action[2] if len(action) > 2 else "",
                    "angular_velocity": obs.get("angular_velocity", ""),
                    "remaining_overage_time": obs.get("remainingOverageTime", ""),
                }
                action_row.update(source_planet_fields(obs, from_planet_id))
                action_rows.append(action_row)

    return turn_rows, action_rows


def replay_paths(inputs):
    paths = []
    for raw_input in inputs:
        path = Path(raw_input)
        if path.is_dir():
            paths.extend(sorted(path.glob("*.json")))
        elif path.is_file():
            paths.append(path)
        else:
            raise FileNotFoundError(f"No replay file or directory found: {path}")
    return paths


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert Orbit Wars replay JSON files into CSV feature tables."
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        default=[str(DEFAULT_INPUT)],
        help="Replay JSON files or directories containing replay JSON files.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default=str(DEFAULT_OUTPUT),
        help="Directory where CSV outputs should be written.",
    )
    parser.add_argument(
        "--turns-file",
        default="player_turns.csv",
        help="Filename for the per-player-turn table.",
    )
    parser.add_argument(
        "--actions-file",
        default="actions.csv",
        help="Filename for the per-action table.",
    )
    parser.add_argument(
        "--no-actions",
        action="store_true",
        help="Only write the per-player-turn table.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    paths = replay_paths(args.inputs)
    output_dir = Path(args.output_dir)

    all_turn_rows = []
    all_action_rows = []

    for path in paths:
        turn_rows, action_rows = parse_replay(path)
        all_turn_rows.extend(turn_rows)
        all_action_rows.extend(action_rows)

    turn_path = output_dir / args.turns_file
    write_csv(turn_path, PLAYER_TURN_FIELDS, all_turn_rows)

    if not args.no_actions:
        action_path = output_dir / args.actions_file
        write_csv(action_path, ACTION_FIELDS, all_action_rows)
    else:
        action_path = None

    print(f"Parsed {len(paths)} replay(s)")
    print(f"Wrote {len(all_turn_rows)} player-turn rows to {turn_path}")
    if action_path is not None:
        print(f"Wrote {len(all_action_rows)} action rows to {action_path}")


if __name__ == "__main__":
    main()
