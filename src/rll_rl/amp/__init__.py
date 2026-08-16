"""Adversarial Motion Priors."""

from rll_rl.amp.config import (
    AMPAlgorithmCfg as AMPAlgorithmCfg,
    AMPDiscriminatorCfg as AMPDiscriminatorCfg,
    AMPMemoryCfg as AMPMemoryCfg,
    AMPRunnerCfg as AMPRunnerCfg,
)
from rll_rl.amp.motion_loader import AMPLoader as AMPLoader

__all__ = [
    "AMP",
    "AMPAlgorithmCfg",
    "AMPLoader",
    "AMPDiscriminatorCfg",
    "AMPMemoryCfg",
    "AMPRunner",
    "AMPRunnerCfg",
]


def __getattr__(name: str):
    if name == "AMP":
        from rll_rl.amp.amp import AMP

        return AMP
    if name == "AMPRunner":
        from rll_rl.amp.runner import AMPRunner

        return AMPRunner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
