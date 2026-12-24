"""Rank 6 — Taint-gated RL reward shaping, RND/E3B curiosity, Go-Explore, & Recurrent PPO trainer."""

from goldsrc_gym.agents.evaluation import EvalScore, evaluate_baselines, evaluate_checkpoint
from goldsrc_gym.agents.go_explore_pool import FrontierCellEntry, GoExploreFrontierPool
from goldsrc_gym.agents.ppo_lstm_torch import build_recurrent_actor_critic, is_torch_available
from goldsrc_gym.agents.reward_shaping import TaintGatedRewardShaper
from goldsrc_gym.agents.rnd_e3b import RndE3bCuriosity, extract_policy_feature_vector
from goldsrc_gym.agents.rollout_buffer import RecurrentRolloutBuffer
from goldsrc_gym.agents.trainer import (
    ACTION_PALETTE,
    CampaignRLTrainer,
    RecurrentNumpyPpoPolicy,
    TrainerConfig,
    TrainingSummary,
)

__all__ = [
    "ACTION_PALETTE",
    "CampaignRLTrainer",
    "EvalScore",
    "FrontierCellEntry",
    "GoExploreFrontierPool",
    "RecurrentNumpyPpoPolicy",
    "RecurrentRolloutBuffer",
    "RndE3bCuriosity",
    "TaintGatedRewardShaper",
    "TrainerConfig",
    "TrainingSummary",
    "build_recurrent_actor_critic",
    "evaluate_baselines",
    "evaluate_checkpoint",
    "extract_policy_feature_vector",
    "is_torch_available",
]
