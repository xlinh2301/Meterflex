"""MeterFlex: CTC-free autoregressive recogniser for water-meter reading."""

from .neck import PARNResidualNeck

__all__ = [
    "MeterFlexModel",
    "PARNResidualNeck",
    "MeterFlexHead",
    "MeterFlexDecode",
    "MeterFlexLoss",
    "FrozenTeacherAnchor",
]


def __getattr__(name: str):
    if name == "MeterFlexModel":
        from .model import MeterFlexModel
        return MeterFlexModel
    if name in ("MeterFlexHead", "MeterFlexDecode"):
        from . import decoder
        return getattr(decoder, name)
    if name in ("MeterFlexLoss", "FrozenTeacherAnchor"):
        from . import losses
        return getattr(losses, name)
    raise AttributeError(name)
