# Self-Learning RL & Cross-Modal Video Priors Specification

> Back to [**Documentation Hub (`docs/README.md`)**](../README.md) · Implementations: [`../../src/goldsrc_gym/agents/`](../../src/goldsrc_gym/agents/) and [`../../src/goldsrc_gym/video_priors/`](../../src/goldsrc_gym/video_priors/).

## 0. What Is Implemented

- `CampaignRLTrainer` trains a small recurrent NumPy policy. Gradients do not flow back through time, so it cannot learn tasks that need long memory.
- `build_recurrent_actor_critic` defines a PyTorch LSTM network. The trainer does not use it yet.
- `Go-Explore` restarts work in the procedural rooms only. Engine workers provide no snapshots yet.
- The video pipeline is experimental and has only been tried on frames from the procedural rooms.

## 1. Taint-Gated Combined Reward Function

At decision step $t$ (4 lockstep `100 Hz` ticks = `25 Hz`), given monotonic taint $\tau_t \in \{0, 1\}$ and taint transition indicator $\Delta \tau_t = \max(0, \tau_t - \tau_{t-1})$:

$$r_t = (1 - \tau_t)\Big[r^{\text{ext}}_t + \beta \, r^{\text{RND}}_t + \gamma_E \, r^{\text{E3B}}_t + \alpha_V \big(\gamma \, \Phi(s_{t+1}) - \Phi(s_t)\big)\Big] - \lambda \, \Delta \tau_t$$

- **Why gate on $(1 - \tau_t)$:** Any reward earned after an engine fallback ($\tau_t = 1$) is identically zero, and triggering taint incurs penalty $-\lambda$. The policy never learns to exploit engine bugs.
- **Why $\gamma \Phi(s_{t+1}) - \Phi(s_t)$ telescopes:** Potential-based shaping (Ng et al., 1999) preserves optimal policy invariance while guiding deep multi-room puzzles (`c2a4` Blast Pit, `c3a2` Lambda Core) when a human longplay prior is available. Setting $\alpha_V = 0$ yields pure autonomous zero-video discovery.

## 2. Taint-Gated `Go-Explore` Savestate Frontier (`go_explore_pool.py`)

- Keys cells by `(map_stem, quantized_xyz_128u, world_trigger_milestone_bits)`.
- Rejects any `try_archive(...)` call whenever `tainted == True`.
- Samples frontier starting states via an Upper-Confidence / Inverse-Visit-Count weight $w(c) = \frac{1 + \text{progress}(c)}{\sqrt{1 + n_{\text{visits}}(c)}}$ so workers focus on newly unlocked rooms and `trigger_changelevel` boundaries rather than replaying `c0a0` from scratch on death.

## 3. Cross-Modal Playthrough Video Pipeline (`video_priors/`)

1. **Speedrun Anomaly Filter (`speedrun_filter.py`):** Rejects video segments exhibiting bunnyhop air-strafe bursts, explosive boost impulses, or abnormal map-completion times so QA policies learn legitimate trigger paths rather than speedrun skips.
2. **`VPT` Inverse Dynamics (`idm_vpt.py`):** Predicts `(Move, Buttons, DeltaAngles)` from consecutive frames $(o_{t-1}, o_t, o_{t+1})$, trained purely on self-collected domain-randomized procedural gym rollouts.
3. **128-D `VIP + RayCLIP` Shared Latent Space (`vip_rayclip.py`):** Aligns `160x120` RGB frames and `64x36` 3D RayGrids onto unit-norm 128-D vectors with ridge regression, so workers without a GPU can evaluate $\Phi(s_t) = \max_k \langle f_{\text{ray}}(s_t), z^{\text{vid}}_k \rangle$.
