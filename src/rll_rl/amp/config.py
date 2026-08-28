"""RSL-RL style Python configuration classes for AMP."""

from dataclasses import dataclass, field

from rll_rl.logging import LoggerCfg
from rll_rl.ppo.config import PPOActorCriticCfg, PPOAlgorithmCfg


@dataclass
class AMPAlgorithmCfg(PPOAlgorithmCfg):
    class_name: str = "AMP"
    amp_replay_capacity: int = 1_000_000
    task_reward_scale: float = 0.0
    style_reward_scale: float = 1.0


@dataclass
class AMPDiscriminatorCfg:
    class_name: str = "AMPDiscriminator"
    hidden_dims: tuple[int, ...] = (1024, 512)
    learning_rate: float = 5.0e-4
    batch_size: int = 4096
    updates: int = 4
    loss_scale: float = 5.0
    logit_regularization_scale: float = 0.05
    gradient_penalty_scale: float = 5.0
    weight_decay_scale: float = 1.0e-4


@dataclass
class AMPMotionCfg:
    """Expert motion data source; may contain glob patterns."""

    motion_files: tuple[str, ...] = ()


@dataclass
class AMPMemoryCfg:
    class_name: str = "OnPolicyRolloutMemory"
    num_steps_per_env: int = 24


@dataclass
class AMPRunnerCfg:
    seed: int = 1
    device: str | None = None
    max_iterations: int = 1_500
    save_interval: int = 50
    log_interval: int = 1
    obs_groups: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {
            "actor": ("policy",),
            "critic": ("critic",),
            "amp": ("amp",),
        }
    )
    actor_critic: PPOActorCriticCfg = field(default_factory=PPOActorCriticCfg)
    algorithm: AMPAlgorithmCfg = field(default_factory=AMPAlgorithmCfg)
    discriminator: AMPDiscriminatorCfg = field(
        default_factory=AMPDiscriminatorCfg
    )
    memory: AMPMemoryCfg = field(default_factory=AMPMemoryCfg)
    amp: AMPMotionCfg = field(default_factory=AMPMotionCfg)
    logger: LoggerCfg = field(default_factory=LoggerCfg)
