"""
Rank 6 — Optional PyTorch Recurrent PPO (`LSTM`) + `RND` Curiosity Network.

Kept strictly optional so `goldsrc-gym` core installs and tests with `numpy` alone;
install `pip install -e ".[rl]"` to enable GPU training.
"""

from __future__ import annotations

from typing import Any


def is_torch_available() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


def build_recurrent_actor_critic(hidden_dim: int = 256, num_buttons: int = 12) -> Any:
    """Construct a PyTorch LSTM Actor-Critic over 64x36 RayGrid + 12-D proprioception."""
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required for build_recurrent_actor_critic; install `pip install \"goldsrc-gym[rl]\"`."
        ) from exc

    class _RayGridLstmActorCritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ray_conv = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=4, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.Flatten(),
                nn.Linear(32 * 9 * 16, hidden_dim),
                nn.ReLU(),
            )
            self.proprio_mlp = nn.Sequential(
                nn.Linear(12, 64),
                nn.ReLU(),
            )
            self.lstm = nn.LSTM(hidden_dim + 64, hidden_dim, batch_first=True)
            self.button_logits = nn.Linear(hidden_dim, num_buttons)
            self.continuous_mean = nn.Linear(hidden_dim, 4)  # fwd, side, dyaw, dpitch
            self.value_head = nn.Linear(hidden_dim, 1)

        def forward(
            self,
            ray_tensor: "torch.Tensor",
            proprio: "torch.Tensor",
            hx: tuple["torch.Tensor", "torch.Tensor"] | None = None,
        ) -> dict[str, Any]:
            feat = torch.cat([self.ray_conv(ray_tensor), self.proprio_mlp(proprio)], dim=-1)
            seq_in = feat.unsqueeze(1)
            seq_out, next_hx = self.lstm(seq_in, hx)
            h = seq_out.squeeze(1)
            return {
                "button_logits": self.button_logits(h),
                "continuous_mean": torch.tanh(self.continuous_mean(h)),
                "value": self.value_head(h).squeeze(-1),
                "hx": next_hx,
            }

    return _RayGridLstmActorCritic()
