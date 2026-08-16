"""Reusable model building blocks."""

from rll_rl.models.amp import AMPDiscriminator as AMPDiscriminator
from rll_rl.models.amp import RunningMeanStd as RunningMeanStd
from rll_rl.models.base import Model as Model
from rll_rl.models.actors import (
    GaussianActor as GaussianActor,
    SquashedGaussianActor as SquashedGaussianActor,
    init_weights as init_weights,
)
from rll_rl.models.critics import (
    QNetwork as QNetwork,
    TwinQNetwork as TwinQNetwork,
    ValueNetwork as ValueNetwork,
)

__all__ = [
    "GaussianActor",
    "AMPDiscriminator",
    "Model",
    "QNetwork",
    "SquashedGaussianActor",
    "TwinQNetwork",
    "ValueNetwork",
    "WorldModel",
    "RunningMeanStd",
    "init_weights",
]


def __getattr__(name: str):
    if name == "WorldModel":
        from rll_rl.models.world_models import WorldModel

        return WorldModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
