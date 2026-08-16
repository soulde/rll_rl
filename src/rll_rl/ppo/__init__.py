"""Proximal Policy Optimization."""

from rll_rl.ppo.actor_critic import ActorCritic as ActorCritic
from rll_rl.ppo.config import (
    PPOActorCriticCfg as PPOActorCriticCfg,
    PPOAlgorithmCfg as PPOAlgorithmCfg,
    PPOMemoryCfg as PPOMemoryCfg,
    PPORunnerCfg as PPORunnerCfg,
)

__all__ = [
    "ActorCritic",
    "PPO",
    "PPOActorCriticCfg",
    "PPOAlgorithmCfg",
    "PPOMemoryCfg",
    "PPORunner",
    "PPORunnerCfg",
]


def __getattr__(name: str):
    if name == "PPO":
        from rll_rl.ppo.ppo import PPO

        return PPO
    if name == "PPORunner":
        from rll_rl.ppo.runner import PPORunner

        return PPORunner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
