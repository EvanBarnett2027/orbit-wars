"""
Build hard-case regression tests from replays and from our own losses.

A "hard case" is a saved observation plus a behavioral assertion that
the policy must continue to satisfy. The assertion is an ENVELOPE, not
a fixed action -- we do not want to overfit to a single historical play.

Examples of envelopes:
  - no illegal moves emitted
  - no fleet launched into the sun (segment_hits_sun is False)
  - at least N ships remain on a planet with M incoming enemy ships
  - if ETA > remaining_turns, do not launch (late-game)
  - chosen target has production >= P when launching > K ships

Output format (one JSON object per line):

    {
      "id": "ep76408998-step213-p0",
      "source": "replays/games/episode-76408998.json",
      "obs": { ... full observation dict ... },
      "asserts": [
        {"kind": "no_illegal_moves"},
        {"kind": "no_sun_launch"},
        {"kind": "reserve_on_planet", "planet_id": 14, "min_ships": 8}
      ],
      "note": "p0 was about to die because they emptied planet 14"
    }

Saved to: tests/hard_cases.jsonl

Run as:
    python research/make_cases.py --replay replays/games/episode-76408998.json \
                                   --step 213 --player 0 --note "..."
or in batch mode:
    python research/make_cases.py --auto-mine replays/games/
"""
