"""FlexReader decoders.

Submodules are imported lazily (via the PaddleOCR registries or explicit
``architectures.flex_reader.<module>`` paths) to avoid circular imports with
``ppocr.postprocess`` / ``ppocr.losses``.
"""

__all__ = [
    "FlexReaderAutoregressiveHead",
    "FlexGuidedModel",
    "FlexGuidedLoss",
    "FlexAutoregressiveDecode",
]


def __getattr__(name):
    if name == "FlexReaderAutoregressiveHead":
        from .flex_ar import FlexReaderAutoregressiveHead as obj
    elif name in ("FlexGuidedModel", "FlexGuidedLoss"):
        from . import flex_guided
        obj = getattr(flex_guided, name)
    elif name == "FlexAutoregressiveDecode":
        from .flex_postprocess import FlexAutoregressiveDecode as obj
    else:
        raise AttributeError(name)
    return obj
