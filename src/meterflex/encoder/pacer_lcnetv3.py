"""PacerLCNetV3 visual encoder wrapper.

Extracts a pooled semantic feature map ``S`` alongside an unpooled
intermediate feature map ``H`` (12 rows) for the PARN residual neck.
"""

from __future__ import annotations

from ppocr.modeling.backbones import build_backbone
from ppocr.modeling.backbones.pacer_lcnet import PacerLCNetV3


def build_pacer_encoder(backbone_cfg: dict) -> PacerLCNetV3:
    """Build the PacerLCNetV3 encoder from a PaddleOCR backbone config dict."""
    return build_backbone(dict(backbone_cfg), model_type="rec")


__all__ = ["PacerLCNetV3", "build_pacer_encoder"]
