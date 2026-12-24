"""
Rank 6 — Upstream Taint-Gated Reward Combiner.

Implements:
  r_t = (1 - tau_t) * [ r_ext + beta * r_rnd + gamma_e * r_e3b + alpha_v * (gamma * Phi(s') - Phi(s)) ]
        - lambda * Delta_tau_t
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class TaintGatedRewardShaper:
    beta_rnd: float = 0.25
    gamma_e3b: float = 0.15
    alpha_video: float = 0.50
    discount_gamma: float = 0.995
    taint_penalty_lambda: float = 2.0

    def compute(
        self,
        extrinsic_reward: float,
        novelty_score: float,
        phi_prev: float = 0.0,
        phi_next: float = 0.0,
        tainted: bool = False,
        newly_tainted: bool = False,
        e3b_bonus: float = 0.0,
    ) -> float:
        delta_tau = 1.0 if newly_tainted else 0.0
        if tainted:
            return float(-self.taint_penalty_lambda * delta_tau)

        video_shaping = self.alpha_video * (self.discount_gamma * float(phi_next) - float(phi_prev))
        clean_total = (
            float(extrinsic_reward)
            + self.beta_rnd * float(novelty_score)
            + self.gamma_e3b * float(e3b_bonus)
            + video_shaping
        )
        return float(clean_total - self.taint_penalty_lambda * delta_tau)
