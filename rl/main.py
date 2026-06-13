"""Kaggle submission entry point for the RL agent (tarball root file).

Kaggle imports this and calls `agent(obs)`. All logic lives in
kaggle_agent.py; weights load lazily from weights.npz next to it.
"""

from kaggle_agent import agent  # noqa: F401
