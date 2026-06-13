#!/usr/bin/env python3
"""
Download Orbit Wars replays from top leaderboard players.

Default usage:
    python -m research.replays.download

This pulls the leaderboard, discovers each top team's latest submission ID
by traversing the episode graph starting from your own submission, then
downloads replay JSONs to artifacts/replays/raw as `episode-<id>.json`.

Kaggle's public API exposes `list_submission_episodes(submission_id)` but no
direct team->submission lookup. Episodes carry every participating agent's
team_id+submission_id, so listing episodes for one submission yields a map of
other (team_id -> submission_id). We seed from your own latest submission and
expand outward until every target team is covered.
"""

import argparse
import shutil
import sys
import time
from pathlib import Path
from typing import Optional

from kaggle.api.kaggle_api_extended import KaggleApi

DEFAULT_COMPETITION = "orbit-wars"
DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[2] / "artifacts" / "replays" / "raw"
)


def get_top_teams(api: KaggleApi, competition: str, top_n: int) -> list[tuple[int, str, float]]:
    """Return top-N leaderboard entries as (team_id, team_name, score)."""
    rows = api.competition_leaderboard_view(
        competition, page_size=min(top_n, 200)
    ) or []
    return [(r.team_id, r.team_name, float(r.score or 0)) for r in rows[:top_n]]


def find_own_submission_id(api: KaggleApi, competition: str) -> int:
    """Return our latest completed submission ID for the competition."""
    with api.build_kaggle_client() as client:
        from kagglesdk.competitions.types.competition_api_service import (
            ApiListSubmissionsRequest,
        )
        req = ApiListSubmissionsRequest()
        req.competition_name = competition
        resp = client.competitions.competition_api_client.list_submissions(req)
    subs = resp.submissions or []
    if not subs:
        raise SystemExit(
            f"No submissions found for '{competition}'. Submit an agent first or "
            "pass --seed-submission <id>."
        )
    return int(subs[0].ref)


def list_episodes(api: KaggleApi, submission_id: int):
    """Wrap competition_list_episodes with a small retry."""
    for attempt in range(3):
        try:
            return api.competition_list_episodes(submission_id) or []
        except Exception as e:
            if attempt == 2:
                print(f"  ! failed to list episodes for sub {submission_id}: {e}",
                      file=sys.stderr)
                return []
            time.sleep(1 + attempt)
    return []


def discover_team_submissions(
    api: KaggleApi,
    seed_submission_id: int,
    wanted_team_ids: set[int],
    rank_by_team: dict[int, int],
    max_expansions: int = 50,
) -> dict[int, int]:
    """BFS the episode graph until every wanted team is mapped or we run out.

    Returns team_id -> most-recent submission_id seen for that team.

    Strategy: expand the submission whose team currently has the highest
    leaderboard position (= lowest rank number). Top teams play other top
    teams, so chasing the highest known rank converges fastest. Teams not on
    the leaderboard get a sentinel rank that sorts after every known team.
    """
    team_to_sub: dict[int, int] = {}
    sub_to_team: dict[int, int] = {}
    visited_subs: set[int] = set()
    # Use a list as a priority frontier instead of deque; small set so O(n) ok.
    frontier: list[int] = [seed_submission_id]
    sub_to_team[seed_submission_id] = -1  # unknown rank for the seed
    sentinel_rank = max(rank_by_team.values(), default=0) + 1
    expansions = 0

    def sub_priority(sid: int) -> int:
        tid = sub_to_team.get(sid)
        if tid is None:
            return sentinel_rank
        return rank_by_team.get(tid, sentinel_rank)

    while frontier and (wanted_team_ids - team_to_sub.keys()) and expansions < max_expansions:
        frontier.sort(key=sub_priority)
        sub_id = frontier.pop(0)
        if sub_id in visited_subs:
            continue
        visited_subs.add(sub_id)
        expansions += 1

        episodes = list_episodes(api, sub_id)
        new_targets = 0
        new_subs = 0
        for ep in episodes:
            for agent in ep.agents or []:
                tid = agent.team_id
                sid = agent.submission_id
                if not tid or not sid:
                    continue
                if tid not in team_to_sub:
                    team_to_sub[tid] = sid
                    sub_to_team[sid] = tid
                    if sid not in visited_subs:
                        frontier.append(sid)
                        new_subs += 1
                    if tid in wanted_team_ids:
                        new_targets += 1

        remaining = wanted_team_ids - team_to_sub.keys()
        print(
            f"  expand sub {sub_id} (rank {sub_priority(sub_id)}): "
            f"{len(episodes)} ep, +{new_targets} targets, +{new_subs} subs, "
            f"{len(remaining)}/{len(wanted_team_ids)} still missing"
        )

    return team_to_sub


def download_replay(
    api: KaggleApi,
    episode_id: int,
    output_dir: Path,
) -> tuple[Optional[Path], bool]:
    """Download an episode replay to output_dir/episode-<id>.json.

    Returns (path, was_downloaded). was_downloaded is False if the file already
    existed, True if we fetched it this call, and (None, False) on failure.
    """
    target = output_dir / f"episode-{episode_id}.json"
    if target.exists():
        return target, False

    tmp_dir = output_dir / ".tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        api.competition_episode_replay(
            episode_id=episode_id, path=str(tmp_dir), quiet=True
        )
    except Exception as e:
        print(f"  ! failed to download replay for episode {episode_id}: {e}",
              file=sys.stderr)
        return None, False

    src = tmp_dir / f"episode-{episode_id}-replay.json"
    if not src.exists():
        print(f"  ! expected {src} not found", file=sys.stderr)
        return None, False
    shutil.move(str(src), target)
    return target, True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--competition", default=DEFAULT_COMPETITION)
    parser.add_argument(
        "--top", type=int, default=20,
        help="Number of leaderboard teams to pull replays from (default: 20).",
    )
    parser.add_argument(
        "--per-team", type=int, default=5,
        help="Max replays to download per team (default: 5).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT,
        help=f"Where to save replays (default: {DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--seed-submission", type=int, default=None,
        help="Submission ID to seed team-discovery from. Defaults to your latest.",
    )
    parser.add_argument(
        "--wins-only", action="store_true",
        help="Only download episodes the target team won (reward > 0).",
    )
    parser.add_argument(
        "--max-expansions", type=int, default=50,
        help="Cap on BFS expansions while mapping team_id -> submission_id.",
    )
    args = parser.parse_args()

    api = KaggleApi()
    api.authenticate()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Fetching top {args.top} teams from '{args.competition}' leaderboard...")
    top = get_top_teams(api, args.competition, args.top)
    if not top:
        raise SystemExit("Empty leaderboard.")
    for rank, (tid, name, score) in enumerate(top, 1):
        print(f"  #{rank:2d} team={tid} score={score:>6.1f} {name}")

    # Pull a broader leaderboard slice to rank-prioritize BFS frontier — many
    # discovered teams sit below the top-N we're targeting, and we want to
    # expand the highest-ranked known team first to converge on the leaders.
    broad = get_top_teams(api, args.competition, max(args.top * 10, 200))
    rank_by_team = {tid: rank for rank, (tid, _, _) in enumerate(broad, 1)}

    seed_sub = args.seed_submission or find_own_submission_id(api, args.competition)
    print(f"\nSeeding discovery from submission {seed_sub}...")

    wanted_team_ids = {tid for tid, _, _ in top}
    team_to_sub = discover_team_submissions(
        api, seed_sub, wanted_team_ids, rank_by_team,
        max_expansions=args.max_expansions,
    )

    missing = wanted_team_ids - team_to_sub.keys()
    if missing:
        print(f"\n! couldn't resolve submission IDs for teams: {sorted(missing)}",
              file=sys.stderr)

    print("\nDownloading replays...")
    total_new = 0
    total_skipped = 0
    for rank, (tid, name, _) in enumerate(top, 1):
        sub_id = team_to_sub.get(tid)
        if not sub_id:
            print(f"  #{rank:2d} {name}: no submission id known, skipping")
            continue

        episodes = list_episodes(api, sub_id)
        # Most-recent first; only fully completed public episodes.
        episodes = [
            ep for ep in episodes
            if ep.state.name == "COMPLETED" and ep.type.name == "EPISODE_TYPE_PUBLIC"
        ]
        if args.wins_only:
            episodes = [
                ep for ep in episodes
                if any(a.team_id == tid and (a.reward or 0) > 0 for a in (ep.agents or []))
            ]
        episodes.sort(key=lambda e: e.end_time or e.create_time, reverse=True)
        episodes = episodes[: args.per_team]

        print(f"  #{rank:2d} {name} (sub {sub_id}): {len(episodes)} episode(s)")
        for ep in episodes:
            path, downloaded = download_replay(api, ep.id, args.output_dir)
            if path is None:
                continue
            if downloaded:
                total_new += 1
                print(f"      + {path.name}")
            else:
                total_skipped += 1
                print(f"      = {path.name} (already had)")

    tmp_dir = args.output_dir / ".tmp"
    if tmp_dir.exists() and not any(tmp_dir.iterdir()):
        tmp_dir.rmdir()

    print(f"\nDone. New: {total_new}, already had: {total_skipped}. "
          f"Output: {args.output_dir}")


if __name__ == "__main__":
    main()
