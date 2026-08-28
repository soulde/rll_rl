"""Adversarial Motion Priors built on rll_rl PPO.

Algorithm synced with soulde/rsl_rl (dev) ``rsl_rl/algorithms/amp.py``:
separate discriminator optimizer/update loop, policy+replay vs expert
least-squares GAN loss, logit regularization, expert gradient penalty,
weight decay in the loss, shared AMP normalizer, and additive
task/style reward mixing.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from rll_rl.amp.config import AMPAlgorithmCfg, AMPDiscriminatorCfg
from rll_rl.memories import (
    AMPExpertSource,
    AMPTransitionBatch,
    AMPTransitionMemory,
    OnPolicyRolloutMemory,
)
from rll_rl.models import AMPDiscriminator, RunningMeanStd
from rll_rl.ppo import ActorCritic
from rll_rl.ppo.ppo import PPO


class AMP(PPO):
    """PPO augmented with an adversarial motion discriminator."""

    def __init__(
        self,
        cfg: AMPAlgorithmCfg,
        policy: ActorCritic,
        discriminator: AMPDiscriminator,
        expert_source: AMPExpertSource,
        discriminator_cfg: AMPDiscriminatorCfg,
        amp_observation_dim: int,
        device: str | torch.device,
    ) -> None:
        super().__init__(cfg, policy, device)
        self.discriminator_cfg = discriminator_cfg
        self.discriminator = discriminator.to(self.device)
        self.expert_source = expert_source
        self.amp_state_dim = amp_observation_dim
        self.normalizer = RunningMeanStd(amp_observation_dim).to(self.device)
        self.amp_replay = AMPTransitionMemory(
            cfg.amp_replay_capacity,
            amp_observation_dim,
            self.device,
        )
        self.optimizer = torch.optim.Adam(
            [{"params": self.policy.parameters()}],
            lr=self.learning_rate,
        )
        self.discriminator_optimizer = torch.optim.Adam(
            self.discriminator.parameters(),
            lr=discriminator_cfg.learning_rate,
        )
        self.task_reward_scale = cfg.task_reward_scale
        self.style_reward_scale = cfg.style_reward_scale
        self._rollout_amp_transitions: list[torch.Tensor] = []
        self.style_rewards = torch.zeros(1, device=self.device)

    def add_amp_transition(
        self,
        state: torch.Tensor,
        next_state: torch.Tensor,
        valid: torch.Tensor | None = None,
    ) -> None:
        """Queue one env step of AMP transitions for the discriminator update.

        ``valid`` masks out environments whose post-step observation is an
        automatic reset; masked transitions are dropped.
        """
        transition = torch.cat(
            (state.to(self.device), next_state.to(self.device)), dim=-1
        ).detach()
        if valid is not None:
            transition = transition[valid.to(self.device, dtype=torch.bool)]
        if transition.shape[0] > 0:
            self._rollout_amp_transitions.append(transition)

    def _normalize_amp_transitions(self, transitions: torch.Tensor) -> torch.Tensor:
        state, next_state = transitions.split(self.amp_state_dim, dim=-1)
        return torch.cat(
            (self.normalizer.normalize(state), self.normalizer.normalize(next_state)),
            dim=-1,
        )

    @torch.no_grad()
    def combine_rewards(
        self,
        state: torch.Tensor,
        next_state: torch.Tensor,
        task_reward: torch.Tensor,
        valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        state = self.normalizer.normalize(state.to(self.device))
        next_state = self.normalizer.normalize(next_state.to(self.device))
        style_reward = self.discriminator.style_reward(
            state, next_state
        ).squeeze(-1)
        task_reward = task_reward.to(self.device).reshape_as(style_reward)
        if valid is not None:
            style_reward = style_reward.masked_fill(
                ~valid.to(self.device, dtype=torch.bool), 0.0
            )
        reward = (
            self.task_reward_scale * task_reward
            + self.style_reward_scale * style_reward
        )
        self.style_rewards = style_reward
        return reward, style_reward

    def update(self, memory: OnPolicyRolloutMemory) -> dict[str, float]:
        online = (
            torch.cat(self._rollout_amp_transitions, dim=0)
            if self._rollout_amp_transitions
            else None
        )
        self._rollout_amp_transitions.clear()

        metrics = super().update(memory)
        if online is not None:
            metrics.update(self._update_discriminator(online))
            state, next_state = online.split(self.amp_state_dim, dim=-1)
            for index in range(0, state.shape[0], 4096):
                self.amp_replay.add(state[index : index + 4096], next_state[index : index + 4096])
        return metrics

    def _update_discriminator(self, online: torch.Tensor) -> dict[str, float]:
        cfg = self.discriminator_cfg
        mean_prediction_loss = 0.0
        mean_gradient_penalty = 0.0
        mean_total_loss = 0.0

        for _ in range(cfg.updates):
            policy_indexes = torch.randint(
                online.shape[0], (cfg.batch_size,), device=online.device
            )
            policy_samples = online[policy_indexes]
            replay_samples = (
                self.amp_replay.sample(cfg.batch_size)
                if self.amp_replay.size > 0
                else None
            )
            expert_samples = self.expert_source.sample(
                cfg.batch_size, self.device
            )
            replay_states = (
                torch.cat(
                    (replay_samples.state, replay_samples.next_state), dim=-1
                ).to(self.device)
                if replay_samples is not None
                else None
            )
            expert_states = torch.cat(
                (expert_samples.state, expert_samples.next_state), dim=-1
            ).to(self.device)

            with torch.no_grad():
                # One shared scaler updated from policy/replay/expert states and
                # applied independently to both sides of every transition.
                raw_state_parts = [
                    *policy_samples.split(self.amp_state_dim, dim=-1),
                    *expert_states.split(self.amp_state_dim, dim=-1),
                ]
                if replay_states is not None:
                    raw_state_parts.extend(
                        replay_states.split(self.amp_state_dim, dim=-1)
                    )
                self.normalizer.update(torch.cat(raw_state_parts, dim=0))
            policy_samples = self._normalize_amp_transitions(policy_samples)
            replay_samples = (
                self._normalize_amp_transitions(replay_states)
                if replay_states is not None
                else policy_samples
            )
            expert_samples = self._normalize_amp_transitions(expert_states)
            expert_samples.requires_grad_(True)

            policy_replay = torch.cat((policy_samples, replay_samples), dim=0)
            policy_predictions = self.discriminator(
                *policy_replay.split(self.amp_state_dim, dim=-1)
            )
            expert_predictions = self.discriminator(
                *expert_samples.split(self.amp_state_dim, dim=-1)
            )
            prediction_loss = 0.5 * (
                F.mse_loss(policy_predictions, -torch.ones_like(policy_predictions))
                + F.mse_loss(expert_predictions, torch.ones_like(expert_predictions))
            )
            loss = prediction_loss

            loss = (
                loss
                + cfg.logit_regularization_scale
                * self.discriminator.head.weight.square().sum()
            )

            expert_gradient = torch.autograd.grad(
                expert_predictions,
                expert_samples,
                grad_outputs=torch.ones_like(expert_predictions),
                create_graph=True,
                retain_graph=True,
                only_inputs=True,
            )[0]
            gradient_penalty = expert_gradient.square().sum(dim=-1).mean()
            loss = loss + cfg.gradient_penalty_scale * gradient_penalty

            all_weights = torch.cat(
                [
                    module.weight.flatten()
                    for module in self.discriminator.modules()
                    if isinstance(module, nn.Linear)
                ]
            )
            loss = loss + cfg.weight_decay_scale * all_weights.square().sum()
            loss = cfg.loss_scale * loss

            self.discriminator_optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                self.discriminator.parameters(), self.cfg.max_grad_norm
            )
            self.discriminator_optimizer.step()

            mean_prediction_loss += prediction_loss.item()
            mean_gradient_penalty += gradient_penalty.item()
            mean_total_loss += loss.item()

        divisor = float(cfg.updates)
        return {
            "amp_discriminator": mean_total_loss / divisor,
            "amp_prediction": mean_prediction_loss / divisor,
            "amp_gradient_penalty": mean_gradient_penalty / divisor,
            "amp_style_reward": self.style_rewards.mean().item(),
        }
