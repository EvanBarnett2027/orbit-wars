"""
Regression tests built from replay-derived hard cases.

Reads tests/hard_cases.jsonl. For each entry:
  - call agent.policy.agent(case["obs"])
  - for each assertion in case["asserts"], check that the returned moves
    satisfy the assertion (the assertion kinds are defined in
    research/make_cases.py)

A regression here MUST block the keep/discard decision in
research/score.py. Adding new cases is cheap; removing them requires a
written reason in research/memory.md.
"""
