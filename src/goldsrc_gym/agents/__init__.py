"""Rank 6 — Taint-gated RL reward shaping, Go-Explore frontier pool & optional PyTorch LSTM-PPO."""

from goldsrc_gym.agents.go_explore_pool import FrontierCellEntry, GoExploreFrontierPool
from goldsrc_gym.agents.ppo_lstm_torch import build_recurrent_actor_critic, is_torch_available
from goldsrc_gym.agents.reward_shaping import TaintGatedRewardShaper

__all__ = [
    "FrontierCellEntry",
    "GoExploreFrontierPool",
    "TaintGatedRewardShaper",
    "build_recurrent_actor_critic",
    "is_torch_available",
]
