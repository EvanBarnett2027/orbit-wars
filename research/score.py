"""Shared metrics and the keep/discard decision rule.

================================================================
  FROZEN AFTER STEP 6 OF docs/instructions.tex
================================================================

Once experiments start, this file MUST NOT be edited by the
auto-research loop. Only humans may change EPS_PRIMARY, EPS_SCORE,
or the rules in keep_or_discard, and any change must be logged in
research/memory.md with a date and reason. Otherwise the loop can
quietly improve the measurement instead of the policy.

API
---
    primary_metric(matches) -> float
        Mean match points: +1 win, 0 tie, -1 loss, None -> 0.

    score_diff(matches) -> float
        Mean (candidate_final_ships - opp_final_ships).

    win_rate(matches) -> float
        Wins counted as 1, ties as 0.5, otherwise 0.

    stability(matches) -> dict
        {"illegal_actions": int, "timeouts": int, "avg_steps_alive": float}

    summarize(matches) -> dict
        Roll a list of per-match dicts up to the columns recorded in
        results.tsv (values as natural types; the harness formats them).

    keep_or_discard(prev_row, candidate_row) -> (status, reason)
        Decide whether the candidate row supersedes the previous best.

    latest_baseline_row(tsv_path) -> dict | None
        Most recent row whose status is "baseline" or "keep".

Decision rule
-------------
    DISCARD if hard_regressions > 0
    DISCARD if illegal_actions or timeouts strictly increase
    KEEP    if mean_reward improves by >= EPS_PRIMARY
    KEEP    if score_diff improves by >= EPS_SCORE
            and mean_reward does not regress by more than EPS_PRIMARY
    DISCARD otherwise

EPS values
----------
    EPS_PRIMARY = 0.05
        mean_reward lives in [-1, +1]. On a 200-match validation
        tournament a 0.05 jump is ~10 net wins. Below this the change
        is almost certainly noise from the random / random_legal
        opponents in the league.

    EPS_SCORE = 1000.0
        Average final-ship-count difference. Score_diff against random
        / idle is huge (10k+); against baseline it's near zero. The
        built-in `random` opponent is non-deterministic across reruns,
        so even same-commit tournaments drift. The Step 6 smoke
        measured ~674 ships of drift on a 60-match smoke; on a 200-
        match validation the standard error shrinks ~1.8x to ~370.
        1000 sits comfortably above both -- a same-code rerun can't
        fake a keep.

These are starting values. If two consecutive tournaments at the same
commit produce a delta larger than EPS_PRIMARY (for mean_reward) or
EPS_SCORE (for score_diff), the league is too noisy and the
corresponding EPS must be raised before any keep is honest.

Score_diff is dominated by easy opponents (random/idle). A real
improvement that only shows up against the hard opponents may be
invisible at the all-opponents average. This is a known weakness of
the current rule; per-opponent decomposition is left for a future
revision (see research/memory.md if/when this changes).
"""

import csv
import statistics
from pathlib import Path


EPS_PRIMARY = 0.05
EPS_SCORE = 1000.0


# ---------------------------------------------------------------------
#  Per-match list -> single number
# ---------------------------------------------------------------------

def _reward(m):
    r = m.get("candidate_reward")
    return 0.0 if r is None else float(r)


def primary_metric(matches):
    if not matches:
        return 0.0
    return statistics.mean(_reward(m) for m in matches)


def score_diff(matches):
    if not matches:
        return 0.0
    return statistics.mean(m["ship_diff"] for m in matches)


def win_rate(matches):
    if not matches:
        return 0.0
    n = len(matches)
    wins = sum(1 for m in matches if m.get("candidate_reward") is not None
               and m["candidate_reward"] > 0)
    ties = sum(1 for m in matches if m.get("candidate_reward") is not None
               and m["candidate_reward"] == 0)
    return (wins + 0.5 * ties) / n


def stability(matches):
    if not matches:
        return {"illegal_actions": 0, "timeouts": 0, "avg_steps_alive": 0.0}
    return {
        "illegal_actions": sum(int(m.get("illegal", 0)) for m in matches),
        "timeouts":        sum(int(m.get("timeout", 0)) for m in matches),
        "avg_steps_alive": statistics.mean(int(m.get("steps", 0)) for m in matches),
    }


def summarize(matches):
    s = stability(matches)
    return {
        "mean_reward":     primary_metric(matches),
        "win_rate":        win_rate(matches),
        "score_diff":      score_diff(matches),
        "illegal_actions": s["illegal_actions"],
        "timeouts":        s["timeouts"],
        "avg_steps_alive": s["avg_steps_alive"],
    }


# ---------------------------------------------------------------------
#  Row -> decision
# ---------------------------------------------------------------------

def _as_float(row, key, default=0.0):
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return default


def _as_int(row, key, default=0):
    try:
        return int(float(row[key]))
    except (KeyError, TypeError, ValueError):
        return default


def keep_or_discard(prev, candidate):
    """Decide whether `candidate` supersedes `prev`.

    Both arguments are dicts keyed by results.tsv column names. String
    values (as read back from the TSV) are fine -- this function
    coerces. `prev` may be None for the very first run.

    Returns ("keep" | "discard", human-readable reason).
    """
    if _as_int(candidate, "hard_regressions") > 0:
        return ("discard",
                f"hard_regressions={candidate.get('hard_regressions')} (must be 0)")

    if prev is None:
        return ("keep", "no prior row to compare against")

    if _as_int(candidate, "illegal_actions") > _as_int(prev, "illegal_actions"):
        return ("discard",
                f"illegal_actions {prev.get('illegal_actions')} -> "
                f"{candidate.get('illegal_actions')}")

    if _as_int(candidate, "timeouts") > _as_int(prev, "timeouts"):
        return ("discard",
                f"timeouts {prev.get('timeouts')} -> {candidate.get('timeouts')}")

    primary_delta = _as_float(candidate, "mean_reward") - _as_float(prev, "mean_reward")
    score_delta = _as_float(candidate, "score_diff") - _as_float(prev, "score_diff")

    if primary_delta >= EPS_PRIMARY:
        return ("keep",
                f"mean_reward +{primary_delta:.4f} >= EPS_PRIMARY ({EPS_PRIMARY})")

    if score_delta >= EPS_SCORE and primary_delta >= -EPS_PRIMARY:
        return ("keep",
                f"score_diff +{score_delta:.2f} >= EPS_SCORE ({EPS_SCORE}) "
                f"and mean_reward stable ({primary_delta:+.4f})")

    return ("discard",
            f"mean_reward {primary_delta:+.4f} (need +{EPS_PRIMARY:.2f}), "
            f"score_diff {score_delta:+.2f} (need +{EPS_SCORE:.0f} with stable primary)")


# ---------------------------------------------------------------------
#  results.tsv lookup
# ---------------------------------------------------------------------

def latest_baseline_row(tsv_path):
    """Most recent row whose status is 'baseline' or 'keep'. None if
    no such row exists or the file is missing/empty."""
    p = Path(tsv_path)
    if not p.exists() or not p.read_text().strip():
        return None
    with p.open() as f:
        reader = csv.DictReader(f, delimiter="\t")
        keepers = [r for r in reader if r.get("status") in ("baseline", "keep")]
    return keepers[-1] if keepers else None


# ---------------------------------------------------------------------
#  Sanity demo
# ---------------------------------------------------------------------

if __name__ == "__main__":
    # Hand-checked scenarios so editors of this file can confirm the
    # rule still behaves the way the docstring claims.
    def row(mean=0.5, score=0.0, illegal=0, timeout=0, regr=0):
        return {
            "mean_reward":      f"{mean:.4f}",
            "score_diff":       f"{score:.2f}",
            "illegal_actions":  illegal,
            "timeouts":         timeout,
            "hard_regressions": regr,
        }

    examples = [
        ("no prior row",         None,                    row(0.4, 50)),
        ("clear primary win",    row(0.40, 50),           row(0.50, 60)),
        ("primary noise only",   row(0.40, 50),           row(0.42, 60)),
        ("score-only big jump",  row(0.40, 50),           row(0.41, 1200)),
        ("score-only too small", row(0.40, 50),           row(0.41, 500)),
        ("primary tanks",        row(0.40, 50),           row(0.20, 5000)),
        ("hard_regressions",     row(0.40, 50),           row(0.99, 99999, regr=1)),
        ("new illegal action",   row(0.40, 50, illegal=0), row(0.50, 60, illegal=1)),
        ("flat",                 row(0.40, 50),           row(0.40, 50)),
    ]

    for label, prev, cand in examples:
        verdict, reason = keep_or_discard(prev, cand)
        print(f"{label:24s} -> {verdict:7s}  ({reason})")
