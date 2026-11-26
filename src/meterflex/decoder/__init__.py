"""Decoder and post-processing modules for MeterFlex."""

from .sp_mp_decoder import MeterFlexHead, SPAttention, SPBlock, SPMlp, sinusoid_positional_encoding

__all__ = [
    "MeterFlexHead",
    "MeterFlexDecode",
    "SPAttention",
    "SPBlock",
    "SPMlp",
    "sinusoid_positional_encoding",
]


def __getattr__(name: str):
    if name == "MeterFlexDecode":
        from .postprocess import MeterFlexDecode
        return MeterFlexDecode
    raise AttributeError(name)
