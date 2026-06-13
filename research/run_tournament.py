"""Run a fixed seed/opponent tournament and append one row to results.tsv.

Acceptance example:
    .venv/bin/python research/run_tournament.py \
        --candidate agent/main.py \
        --seeds train \
        --opponents random,league \
        --note "smoke test"
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "research"))

import score  # noqa: E402
from run_match import run_match  # noqa: E402


SEED_DIR = ROOT / "research" / "seeds"
OPPONENTS_DIR = ROOT / "research" / "opponents"
RESULTS_TSV = ROOT / "research" / "results.tsv"
HARD_CASES = ROOT / "tests" / "hard_cases.jsonl"

RESULTS_COLS = [
    "commit",
    "mean_reward",
    "win_rate",
    "score_diff",
    "illegal_actions",
    "timeouts",
    "hard_regressions",
    "status",
    "description",
]


def expand_opponents(spec):
    """Comma-separated agent paths/names. The token 'league' expands
    to every *.py in research/opponents/. Other tokens pass through."""
    out = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        if token == "league":
            league = sorted(OPPONENTS_DIR.glob("*.py"))
            if not league:
                raise SystemExit(f"No agents found in {OPPONENTS_DIR}")
            out.extend(str(p) for p in league)
        else:
            out.append(token)
    return out


def load_seeds(name):
    path = SEED_DIR / f"{name}.txt"
    if not path.exists():
        raise SystemExit(f"Seed file not found: {path}")
    seeds = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        seeds.append(int(line))
    if not seeds:
        raise SystemExit(f"No seeds in {path}. Run Step 5 of docs/instructions.tex.")
    return seeds


def agent_hash(agent_path):
    """Repo is not a git checkout, so identify the candidate by a content
    hash of its directory's .py files."""
    target = Path(agent_path).resolve().parent
    h = hashlib.sha1()
    for f in sorted(target.glob("*.py")):
        h.update(f.read_bytes())
    return h.hexdigest()[:7]


def hard_case_regressions():
    """Count failing hard cases. tests/test_hard_cases.py is wired in
    Step 9; until then, an empty / missing jsonl means 0 regressions."""
    if not HARD_CASES.exists() or not HARD_CASES.read_text().strip():
        return 0
    # TODO(step-9): shell out to `pytest tests/test_hard_cases.py -q` and parse.
    return 0


def append_row(row):
    RESULTS_TSV.parent.mkdir(parents=True, exist_ok=True)
    if not RESULTS_TSV.exists() or not RESULTS_TSV.read_text().strip():
        RESULTS_TSV.write_text("\t".join(RESULTS_COLS) + "\n")
    with RESULTS_TSV.open("a") as f:
        f.write("\t".join(str(row[k]) for k in RESULTS_COLS) + "\n")


def run_pair(candidate, opponent, seed, seat):
    """seat=0 -> candidate plays player 0; seat=1 -> candidate plays player 1."""
    a, b = (candidate, opponent) if seat == 0 else (opponent, candidate)
    res = run_match(a, b, seed)
    cand_idx = seat
    opp_idx = 1 - cand_idx
    return {
        "opponent": opponent,
        "seed": seed,
        "seat": seat,
        "steps":            res["steps"],
        "candidate_reward": res["rewards"][cand_idx],
        "candidate_ships":  res["ships_by_player"][cand_idx],
        "opp_ships":        res["ships_by_player"][opp_idx],
        "ship_diff":        res["ships_by_player"][cand_idx] - res["ships_by_player"][opp_idx],
        "illegal":          res["illegal_actions"][cand_idx],
        "timeout":          res["timeouts"][cand_idx],
        "candidate_status": res["statuses"][cand_idx],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--seeds", required=True,
                    help="Name in research/seeds/ (e.g. 'train')")
    ap.add_argument("--opponents", required=True,
                    help="Comma-separated agents. 'random' is built-in; "
                         "'league' expands to research/opponents/*.py")
    ap.add_argument("--note", default="",
                    help="Human description recorded in results.tsv")
    ap.add_argument("--status", default=None,
                    help="Override the keep/discard verdict. Use 'baseline' for "
                         "the Step 7 reference row, 'smoke' for sanity runs, etc. "
                         "If omitted, score.keep_or_discard fills this in.")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    seeds = load_seeds(args.seeds)
    opponents = expand_opponents(args.opponents)

    matches = []
    for opp in opponents:
        for seed in seeds:
            for seat in (0, 1):
                m = run_pair(args.candidate, opp, seed, seat)
                matches.append(m)
                if not args.quiet:
                    print(f"opp={opp:32s} seed={seed:>10} seat={seat}  "
                          f"reward={m['candidate_reward']!s:>5}  "
                          f"ships {m['candidate_ships']:>4} vs {m['opp_ships']:>4}  "
                          f"status={m['candidate_status']}")

    agg = score.summarize(matches)
    candidate_row = {
        "commit":           agent_hash(args.candidate),
        "mean_reward":      f"{agg['mean_reward']:.4f}",
        "win_rate":         f"{agg['win_rate']:.4f}",
        "score_diff":       f"{agg['score_diff']:.2f}",
        "illegal_actions":  agg["illegal_actions"],
        "timeouts":         agg["timeouts"],
        "hard_regressions": hard_case_regressions(),
    }

    if args.status is not None:
        verdict, reason = args.status, "explicit --status override"
    else:
        prev = score.latest_baseline_row(RESULTS_TSV)
        verdict, reason = score.keep_or_discard(prev, candidate_row)

    candidate_row["status"] = verdict
    candidate_row["description"] = (
        args.note
        or f"opps={','.join(opponents)};seeds={args.seeds}({len(seeds)})"
    )
    append_row(candidate_row)

    print()
    print("Aggregate:", json.dumps(agg, indent=2))
    print(f"Verdict:   {verdict}  ({reason})")
    print(f"Appended to {RESULTS_TSV}")


if __name__ == "__main__":
    main()
