"""
Rank 6 — End-to-End Taint-Gated Recurrent PPO + RND/E3B + Go-Explore Campaign Trainer.

Unites:
  - Vectorized environments (`GoldSrcVectorEnv` procedural gyms OR live `EngineWorkerPool`)
  - Recurrent policy with hidden memory state (zero-dependency NumPy Recurrent Clipped-PPO
    out of the box, plus seamless PyTorch `LSTM` upgrade when `torch` is installed)
  - Upstream taint-gated `RndE3bCuriosity` + optional `VideoProgressPotential` (`VIP + RayCLIP`)
  - `GoExploreFrontierPool` curriculum resets (untainted checkpoints only!)
  - Automatic `oracle/` bug harvesting, `ddmin` trace reduction, and zero-asset `.md`/`.json` export
  - Safe `.npz` checkpoint serialization (`allow_pickle=False`)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import pathlib
from typing import Any
import numpy as np

from goldsrc_gym.agents.go_explore_pool import GoExploreFrontierPool
from goldsrc_gym.agents.reward_shaping import TaintGatedRewardShaper
from goldsrc_gym.agents.rnd_e3b import RndE3bCuriosity, extract_policy_feature_vector
from goldsrc_gym.agents.rollout_buffer import RecurrentRolloutBuffer
from goldsrc_gym.envs.bug_replay import finding_reproduces
from goldsrc_gym.envs.single_env import GoldSrcGymEnv
from goldsrc_gym.envs.vec_env import GoldSrcVectorEnv
from goldsrc_gym.envs.worker_pool import EngineWorkerPool
from goldsrc_gym.oracle.issue_exporter import format_issue_bundle_json, format_issue_markdown
from goldsrc_gym.oracle.trace_bisect import bisect_action_trace
from goldsrc_gym.types import ActionCmd, BugFinding, ButtonMask
from goldsrc_gym.video_priors.ingest_longplay import load_cached_video_latents
from goldsrc_gym.video_priors.train_priors import TrainedVideoPriors
from goldsrc_gym.video_priors.vip_rayclip import VideoProgressPotential

# Discrete macro-action table mapped to full `100 Hz` GoldSrc `ActionCmd` primitives
ACTION_PALETTE: tuple[ActionCmd, ...] = (
    ActionCmd(forward_move=1.0, button_mask=int(ButtonMask.FORWARD)),
    ActionCmd(forward_move=1.0, button_mask=int(ButtonMask.FORWARD | ButtonMask.JUMP | ButtonMask.DUCK)),
    ActionCmd(forward_move=1.0, button_mask=int(ButtonMask.FORWARD | ButtonMask.USE)),
    ActionCmd(forward_move=1.0, button_mask=int(ButtonMask.FORWARD | ButtonMask.ATTACK1)),
    ActionCmd(forward_move=0.6, side_move=-0.7, delta_yaw_deg=-12.0, button_mask=int(ButtonMask.FORWARD)),
    ActionCmd(forward_move=0.6, side_move=0.7, delta_yaw_deg=12.0, button_mask=int(ButtonMask.FORWARD)),
    ActionCmd(forward_move=0.0, button_mask=int(ButtonMask.USE | ButtonMask.ATTACK1)),
    ActionCmd(forward_move=-0.5, button_mask=int(ButtonMask.BACK | ButtonMask.ATTACK2)),
)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


class RecurrentNumpyPpoPolicy:
    """
    Fast, self-contained Elman-GRU Recurrent Actor-Critic trained with Clipped PPO.
    Serializes safely to `.npz` (`allow_pickle=False`) with zero external wheel dependencies.
    """

    def __init__(self, obs_dim: int = 76, hidden_dim: int = 64, num_actions: int = len(ACTION_PALETTE), seed: int = 42) -> None:
        self.obs_dim = int(obs_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_actions = int(num_actions)
        rng = np.random.default_rng(seed)
        self.w_xh = rng.normal(0.0, 1.0 / np.sqrt(obs_dim), size=(obs_dim, hidden_dim)).astype(np.float32)
        self.w_hh = (rng.normal(0.0, 0.25 / np.sqrt(hidden_dim), size=(hidden_dim, hidden_dim))).astype(np.float32)
        self.b_h = np.zeros(hidden_dim, dtype=np.float32)
        self.w_pi = rng.normal(0.0, 0.1, size=(hidden_dim, num_actions)).astype(np.float32)
        self.b_pi = np.zeros(num_actions, dtype=np.float32)
        self.w_v = rng.normal(0.0, 0.1, size=(hidden_dim,)).astype(np.float32)
        self.b_v = np.float32(0.0)

    def step_batch(
        self,
        obs_mat: np.ndarray,
        prev_h: np.ndarray,
        rng: np.random.Generator,
        *,
        greedy: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        next_h = np.tanh(obs_mat @ self.w_xh + prev_h @ self.w_hh + self.b_h).astype(np.float32)
        logits = next_h @ self.w_pi + self.b_pi
        probs = _softmax(logits)
        values = (next_h @ self.w_v + self.b_v).astype(np.float32)

        actions = np.zeros(obs_mat.shape[0], dtype=np.int64)
        log_probs = np.zeros(obs_mat.shape[0], dtype=np.float32)
        for i in range(obs_mat.shape[0]):
            if greedy:
                a = int(np.argmax(probs[i]))
            else:
                a = int(rng.choice(self.num_actions, p=probs[i]))
            actions[i] = a
            log_probs[i] = float(np.log(max(probs[i, a], 1e-8)))
        return actions, log_probs, values, next_h

    def ppo_update(
        self,
        buf: RecurrentRolloutBuffer,
        *,
        lr: float = 0.012,
        clip_eps: float = 0.2,
        epochs: int = 3,
    ) -> dict[str, float]:
        T = buf.ptr
        X = buf.obs[:T].reshape(-1, self.obs_dim)
        H_prev = buf.hidden[:T].reshape(-1, self.hidden_dim)
        A_idx = buf.actions[:T].reshape(-1)
        old_lp = buf.log_probs[:T].reshape(-1)
        adv = buf.advantages[:T].reshape(-1).copy()
        ret = buf.returns[:T].reshape(-1)

        adv = (adv - float(np.mean(adv))) / float(np.std(adv) + 1e-6)
        n_samples = float(max(1, X.shape[0]))
        last_pi_loss = 0.0
        last_v_loss = 0.0

        for _ in range(epochs):
            H = np.tanh(X @ self.w_xh + H_prev @ self.w_hh + self.b_h)
            probs = _softmax(H @ self.w_pi + self.b_pi)
            chosen_p = np.maximum(probs[np.arange(X.shape[0]), A_idx], 1e-8)
            new_lp = np.log(chosen_p)
            ratio = np.exp(np.clip(new_lp - old_lp, -5.0, 5.0))

            unclipped = ratio * adv
            clipped_mask = ((adv > 0) & (ratio > 1.0 + clip_eps)) | ((adv < 0) & (ratio < 1.0 - clip_eps))
            active_adv = np.where(clipped_mask, 0.0, ratio * adv)
            last_pi_loss = float(-np.mean(np.minimum(unclipped, np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv)))

            # Policy gradient wrt logits: -active_adv * (one_hot - probs)
            one_hot = np.zeros_like(probs)
            one_hot[np.arange(X.shape[0]), A_idx] = 1.0
            d_logits = -(active_adv[:, None] * (one_hot - probs)) / n_samples

            v_pred = H @ self.w_v + self.b_v
            v_err = v_pred - ret
            last_v_loss = float(0.5 * np.mean(v_err * v_err))
            d_v = (0.5 * v_err) / n_samples

            grad_w_pi = H.T @ d_logits
            grad_b_pi = np.sum(d_logits, axis=0)
            grad_w_v = H.T @ d_v
            grad_b_v = float(np.sum(d_v))

            d_H = (d_logits @ self.w_pi.T + np.outer(d_v, self.w_v)) * (1.0 - H * H)
            grad_w_xh = X.T @ d_H
            grad_w_hh = H_prev.T @ d_H
            grad_b_h = np.sum(d_H, axis=0)

            self.w_pi -= lr * np.clip(grad_w_pi, -1.0, 1.0)
            self.b_pi -= lr * np.clip(grad_b_pi, -1.0, 1.0)
            self.w_v -= lr * np.clip(grad_w_v, -1.0, 1.0)
            self.b_v = np.float32(self.b_v - lr * np.clip(grad_b_v, -1.0, 1.0))
            self.w_xh -= lr * np.clip(grad_w_xh, -1.0, 1.0)
            self.w_hh -= lr * np.clip(grad_w_hh, -1.0, 1.0)
            self.b_h -= lr * np.clip(grad_b_h, -1.0, 1.0)

        return {"policy_loss": last_pi_loss, "value_loss": last_v_loss}

    def save_npz(self, path: pathlib.Path) -> pathlib.Path:
        out = pathlib.Path(path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            w_xh=self.w_xh,
            w_hh=self.w_hh,
            b_h=self.b_h,
            w_pi=self.w_pi,
            b_pi=self.b_pi,
            w_v=self.w_v,
            b_v=np.array([self.b_v], dtype=np.float32),
        )
        return out

    @classmethod
    def load_npz(cls, path: pathlib.Path) -> RecurrentNumpyPpoPolicy:
        resolved = pathlib.Path(path).expanduser().resolve()
        with np.load(resolved, allow_pickle=False) as d:
            w_xh = np.array(d["w_xh"], dtype=np.float32)
            w_pi = np.array(d["w_pi"], dtype=np.float32)
            pol = cls(obs_dim=w_xh.shape[0], hidden_dim=w_xh.shape[1], num_actions=w_pi.shape[1])
            pol.w_xh = w_xh
            pol.w_hh = np.array(d["w_hh"], dtype=np.float32)
            pol.b_h = np.array(d["b_h"], dtype=np.float32)
            pol.w_pi = w_pi
            pol.b_pi = np.array(d["b_pi"], dtype=np.float32)
            pol.w_v = np.array(d["w_v"], dtype=np.float32)
            pol.b_v = np.float32(d["b_v"][0])
            return pol


@dataclass(slots=True)
class TrainerConfig:
    iterations: int = 10
    steps_per_iter: int = 32
    learning_rate: float = 0.015
    frontier_reset_prob: float = 0.25
    seed: int = 2026
    video_latents_npz: pathlib.Path | None = None
    priors_npz: pathlib.Path | None = None
    checkpoint_out: pathlib.Path | None = None
    repro_dir: pathlib.Path | None = None


@dataclass(slots=True)
class TrainingSummary:
    iterations_completed: int
    total_agent_steps: int
    mean_extrinsic_reward_first: float
    mean_extrinsic_reward_last: float
    frontier_cells_archived: int
    quarantined_taint_events: int
    bugs_discovered: list[BugFinding] = field(default_factory=list)
    exported_repro_files: list[pathlib.Path] = field(default_factory=list)
    checkpoint_path: pathlib.Path | None = None


class CampaignRLTrainer:
    """End-to-end self-learning & automated bug-hunting orchestrator."""

    def __init__(
        self,
        vec_env: GoldSrcVectorEnv | EngineWorkerPool,
        config: TrainerConfig | None = None,
    ) -> None:
        self.vec_env = vec_env
        self.cfg = config or TrainerConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.policy = RecurrentNumpyPpoPolicy(seed=self.cfg.seed)
        self.curiosity = RndE3bCuriosity(num_envs=self.vec_env.num_envs, seed=self.cfg.seed)
        self.frontier = GoExploreFrontierPool(max_entries=512, seed=self.cfg.seed)
        self.shaper = TaintGatedRewardShaper()

        self.video_potential: VideoProgressPotential | None = None
        if self.cfg.video_latents_npz is not None:
            milestones = load_cached_video_latents(self.cfg.video_latents_npz)
            bridge = (
                TrainedVideoPriors.load_npz(self.cfg.priors_npz).to_rayclip_space()
                if self.cfg.priors_npz is not None
                else None
            )
            self.video_potential = VideoProgressPotential(milestones, bridge=bridge)

    def train(self) -> TrainingSummary:
        N = self.vec_env.num_envs
        T = self.cfg.steps_per_iter
        buf = RecurrentRolloutBuffer(
            horizon=T,
            num_envs=N,
            obs_dim=self.policy.obs_dim,
            hidden_dim=self.policy.hidden_dim,
            act_dim=1,
        )

        obs_list = self.vec_env.reset(seed=self.cfg.seed)
        hidden = np.zeros((N, self.policy.hidden_dim), dtype=np.float32)
        # Each trace starts at a cold reset, or at this snapshot after a frontier restore.
        worker_traces: list[list[ActionCmd]] = [[] for _ in range(N)]
        trace_starts: list[bytes | None] = [None] * N

        iter_ext_means: list[float] = []
        bugs_found: list[BugFinding] = []
        seen_bug_keys: set[tuple[str, str]] = set()
        repro_paths: list[pathlib.Path] = []
        taint_events = 0

        for _ in range(self.cfg.iterations):
            buf.clear()
            ext_sum = 0.0

            # Optional Go-Explore frontier curriculum resets on procedural workers
            if len(self.frontier) > 0 and isinstance(self.vec_env, GoldSrcVectorEnv):
                for i, env in enumerate(self.vec_env.envs):
                    if float(self.rng.random()) < self.cfg.frontier_reset_prob:
                        cell = self.frontier.sample_frontier()
                        obs_list[i] = env.restore_snapshot(cell.snapshot_bytes, snapshot_taint=0)
                        hidden[i] = 0.0
                        worker_traces[i].clear()
                        trace_starts[i] = cell.snapshot_bytes

            for _step in range(T):
                feat_mat = np.stack([extract_policy_feature_vector(o) for o in obs_list], axis=0)
                phi_prevs = [
                    self.video_potential.potential(o) if self.video_potential is not None else 0.0
                    for o in obs_list
                ]
                act_indices, log_probs, values, next_hidden = self.policy.step_batch(feat_mat, hidden, self.rng)
                cmds = [ACTION_PALETTE[int(a)] for a in act_indices]
                for i, c in enumerate(cmds):
                    worker_traces[i].append(c)

                next_obs_list, ext_rewards, dones, infos = self.vec_env.step(cmds)
                ext_sum += float(np.sum(ext_rewards))

                shaped_rewards = np.zeros(N, dtype=np.float32)
                for i in range(N):
                    info = infos[i]
                    tainted = bool(info["tainted"])
                    newly_tainted = bool(info["newly_tainted"])
                    if newly_tainted:
                        taint_events += 1

                    rnd_b, e3b_b = self.curiosity.step_worker(i, feat_mat[i], tainted=tainted)
                    phi_next = (
                        self.video_potential.potential(next_obs_list[i])
                        if (self.video_potential is not None and not tainted)
                        else 0.0
                    )
                    shaped_rewards[i] = self.shaper.compute(
                        extrinsic_reward=float(ext_rewards[i]),
                        novelty_score=rnd_b + float(info.get("novelty", 0.0)),
                        phi_prev=phi_prevs[i],
                        phi_next=phi_next,
                        tainted=tainted,
                        newly_tainted=newly_tainted,
                        e3b_bonus=e3b_b,
                    )

                    if info.get("milestone_reached") and info.get("snapshot"):
                        self.frontier.try_archive(
                            cell_key=int(info["cell_key"]),
                            snapshot_bytes=bytes(info["snapshot"]),
                            tainted=tainted,
                            map_stem=str(info["map_stem"]),
                            progress_score=float(ext_rewards[i]),
                        )

                    for finding in info.get("findings", []):
                        bkey = (finding.map_stem, finding.rule_id)
                        if bkey not in seen_bug_keys:
                            seen_bug_keys.add(bkey)
                            bugs_found.append(finding)
                            exported = self._export_bug_repro(
                                finding,
                                list(worker_traces[i]),
                                seed=int(info.get("episode_seed", self.cfg.seed)),
                                start_snapshot=trace_starts[i],
                            )
                            if exported is not None:
                                repro_paths.extend(exported)

                    if dones[i]:
                        next_hidden[i] = 0.0
                        self.curiosity.reset_worker(i)
                        worker_traces[i].clear()
                        trace_starts[i] = None

                buf.add(
                    obs=feat_mat,
                    hidden=hidden,
                    actions=act_indices[:, None],
                    log_probs=log_probs,
                    rewards=shaped_rewards,
                    dones=dones,
                    values=values,
                )
                hidden = next_hidden
                obs_list = next_obs_list

            last_feats = np.stack([extract_policy_feature_vector(o) for o in obs_list], axis=0)
            _, _, last_vals, _ = self.policy.step_batch(last_feats, hidden, self.rng, greedy=True)
            buf.compute_gae(last_vals)
            self.policy.ppo_update(buf, lr=self.cfg.learning_rate)
            iter_ext_means.append(ext_sum / float(N * T))

        ckpt_path: pathlib.Path | None = None
        if self.cfg.checkpoint_out is not None:
            ckpt_path = self.policy.save_npz(self.cfg.checkpoint_out)

        return TrainingSummary(
            iterations_completed=self.cfg.iterations,
            total_agent_steps=self.cfg.iterations * T * N,
            mean_extrinsic_reward_first=iter_ext_means[0] if iter_ext_means else 0.0,
            mean_extrinsic_reward_last=iter_ext_means[-1] if iter_ext_means else 0.0,
            frontier_cells_archived=len(self.frontier),
            quarantined_taint_events=taint_events + self.frontier.quarantined_rejections,
            bugs_discovered=bugs_found,
            exported_repro_files=repro_paths,
            checkpoint_path=ckpt_path,
        )

    def _export_bug_repro(
        self,
        finding: BugFinding,
        raw_trace: list[ActionCmd],
        *,
        seed: int,
        start_snapshot: bytes | None = None,
    ) -> tuple[pathlib.Path, pathlib.Path] | None:
        if self.cfg.repro_dir is None:
            return None

        minimal_trace = raw_trace
        faults: dict[str, Any] = {}
        if isinstance(self.vec_env, GoldSrcVectorEnv):
            simulator = self.vec_env.envs[0].simulator
            assert simulator is not None
            faults = asdict(simulator.faults)

            def _repro_pred(candidate: list[ActionCmd]) -> bool:
                return finding_reproduces(
                    finding.rule_id,
                    candidate,
                    gym_id=finding.map_stem,
                    seed=seed,
                    start_snapshot=start_snapshot,
                    faults=simulator.faults,
                )

            if _repro_pred(raw_trace):
                minimal_trace = bisect_action_trace(raw_trace, _repro_pred, max_evaluations=64)

        out_dir = pathlib.Path(self.cfg.repro_dir).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{finding.map_stem}_{finding.rule_id}".lower()
        md_path = out_dir / f"{stem}.md"
        js_path = out_dir / f"{stem}.json"
        md_path.write_text(
            format_issue_markdown(finding, seed=seed, minimal_trace=minimal_trace, start_snapshot=start_snapshot),
            encoding="utf-8",
        )
        js_path.write_text(
            format_issue_bundle_json(
                finding,
                seed=seed,
                minimal_trace=minimal_trace,
                start_snapshot=start_snapshot,
                faults=faults,
            ),
            encoding="utf-8",
        )
        return md_path, js_path


def evaluate_checkpoint(
    checkpoint_path: pathlib.Path,
    *,
    gym_id: str = "crouch_jump",
    episodes: int = 4,
    seed: int = 2026,
) -> dict[str, Any]:
    policy = RecurrentNumpyPpoPolicy.load_npz(checkpoint_path)
    env = GoldSrcGymEnv(gym_id=gym_id, seed=seed)
    rng = np.random.default_rng(seed)
    total_reward = 0.0
    goals_cleared = 0
    try:
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + ep)
            h = np.zeros((1, policy.hidden_dim), dtype=np.float32)
            for _ in range(260):
                feat = extract_policy_feature_vector(obs)[None, :]
                act_idx, _, _, h = policy.step_batch(feat, h, rng, greedy=True)
                obs, r, done, _ = env.step(ACTION_PALETTE[int(act_idx[0])])
                total_reward += r
                if done:
                    if r >= 4.0:
                        goals_cleared += 1
                    break
    finally:
        env.close()

    return {
        "gym_id": gym_id,
        "episodes": episodes,
        "mean_reward": total_reward / float(max(1, episodes)),
        "goals_cleared": goals_cleared,
    }
