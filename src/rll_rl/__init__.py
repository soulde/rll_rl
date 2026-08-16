"""Environment-agnostic reinforcement learning algorithms."""

from rll_rl.config import (
    config_to_dict,
    get_config_value,
    require_config_value,
)
from rll_rl.amp import (
    AMPAlgorithmCfg,
    AMPDiscriminatorCfg,
    AMPMemoryCfg,
    AMPRunnerCfg,
)
from rll_rl.fastsac import (
    FastSAC,
    FastSACActorCfg,
    FastSACAlgorithmCfg,
    FastSACCriticCfg,
    FastSACRunner,
    FastSACRunnerCfg,
    OffPolicyMemoryCfg,
)
from rll_rl.logging import LoggerCfg, MetricLogger
from rll_rl.ppo import (
    ActorCritic,
    PPO,
    PPOActorCriticCfg,
    PPOAlgorithmCfg,
    PPOMemoryCfg,
    PPORunner,
    PPORunnerCfg,
)
from rll_rl.tdmpc2.config import (
    EpisodeMemoryCfg,
    TDMPC2AlgorithmCfg,
    TDMPC2EnvSpec,
    TDMPC2ModelCfg,
    TDMPC2RunnerCfg,
)

__all__ = [
    "AMP",
    "AMPAlgorithmCfg",
    "AMPDiscriminatorCfg",
    "AMPMemoryCfg",
    "AMPRunner",
    "AMPRunnerCfg",
    "FastSAC",
    "FastSACActorCfg",
    "FastSACAlgorithmCfg",
    "FastSACCriticCfg",
    "FastSACRunner",
    "FastSACRunnerCfg",
    "OffPolicyMemoryCfg",
    "LoggerCfg",
    "MetricLogger",
    "ActorCritic",
    "PPO",
    "PPOActorCriticCfg",
    "PPOAlgorithmCfg",
    "PPOMemoryCfg",
    "PPORunner",
    "PPORunnerCfg",
    "TDMPC2",
    "EpisodeMemoryCfg",
    "TDMPC2AlgorithmCfg",
    "TDMPC2EnvSpec",
    "TDMPC2ModelCfg",
    "TDMPC2Runner",
    "TDMPC2RunnerCfg",
    "config_to_dict",
    "get_config_value",
    "require_config_value",
]


def __getattr__(name: str):
    if name == "AMP":
        from rll_rl.amp import AMP

        return AMP
    if name == "AMPRunner":
        from rll_rl.amp import AMPRunner

        return AMPRunner
    if name == "TDMPC2":
        from rll_rl.tdmpc2 import TDMPC2

        return TDMPC2
    if name == "TDMPC2Runner":
        from rll_rl.tdmpc2 import TDMPC2Runner

        return TDMPC2Runner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
