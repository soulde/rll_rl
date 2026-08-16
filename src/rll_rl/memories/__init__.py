"""Memory buffers used by runners and agents."""

from rll_rl.memories.amp import (
    AMPExpertSource as AMPExpertSource,
    AMPTransitionBatch as AMPTransitionBatch,
    AMPTransitionMemory as AMPTransitionMemory,
    TensorAMPDataset as TensorAMPDataset,
)

from rll_rl.memories.base import Memory as Memory
from rll_rl.memories.off_policy import (
    OffPolicyBatch as OffPolicyBatch,
    OffPolicyReplayMemory as OffPolicyReplayMemory,
)
from rll_rl.memories.on_policy import (
    OnPolicyRolloutBatch as OnPolicyRolloutBatch,
    OnPolicyRolloutMemory as OnPolicyRolloutMemory,
)
from rll_rl.memories.storage import (
    EpisodeListStorage as EpisodeListStorage,
    TensorRingStorage as TensorRingStorage,
    TensorRolloutStorage as TensorRolloutStorage,
)

__all__ = [
    "EpisodeMemory",
    "AMPExpertSource",
    "AMPTransitionBatch",
    "AMPTransitionMemory",
    "Memory",
    "OffPolicyBatch",
    "OffPolicyReplayMemory",
    "OnPolicyRolloutBatch",
    "OnPolicyRolloutMemory",
    "EpisodeListStorage",
    "TensorRingStorage",
    "TensorRolloutStorage",
    "TensorAMPDataset",
]


def __getattr__(name: str):
    if name == "EpisodeMemory":
        from rll_rl.memories.episode import EpisodeMemory

        return EpisodeMemory
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
