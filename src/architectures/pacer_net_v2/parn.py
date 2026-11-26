"""Pitch-Adaptive Rearrangement Neck for PACER-Net v2 screening."""

from __future__ import annotations

import paddle
import paddle.nn as nn
import paddle.nn.functional as F
from paddle import ParamAttr
from paddle.nn.initializer import Constant, KaimingNormal


def _zero_linear(in_features: int, out_features: int) -> nn.Linear:
    return nn.Linear(
        in_features,
        out_features,
        weight_attr=ParamAttr(initializer=Constant(0.0)),
        bias_attr=ParamAttr(initializer=Constant(0.0)),
    )


class PARNResidualNeck(nn.Layer):
    """Zero-initialized post-SVTR residual neck.

    The module receives the existing CTC sequence and the PACER high-resolution
    feature map. Row attention creates vertical-aware evidence, a depthwise
    horizontal mixer models neighboring timestep context, and a zero-initialized
    projection adds the correction to the original sequence.
    """

    def __init__(
        self,
        sequence_dim: int,
        high_res_channels: int,
        hidden_dim: int = 64,
        kernel_size: int = 3,
    ):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd")
        self.sequence_dim = int(sequence_dim)
        self.high_res_channels = int(high_res_channels)
        self.hidden_dim = int(hidden_dim)

        self.row_score = nn.Conv2D(
            self.high_res_channels,
            1,
            kernel_size=1,
            weight_attr=ParamAttr(initializer=KaimingNormal()),
            bias_attr=ParamAttr(initializer=Constant(0.0)),
        )
        self.row_projection = nn.Linear(
            self.high_res_channels,
            self.sequence_dim,
            weight_attr=ParamAttr(initializer=KaimingNormal()),
            bias_attr=ParamAttr(initializer=Constant(0.0)),
        )
        self.sequence_projection = nn.Linear(
            self.sequence_dim,
            self.hidden_dim,
            weight_attr=ParamAttr(initializer=KaimingNormal()),
            bias_attr=ParamAttr(initializer=Constant(0.0)),
        )
        self.horizontal_mixer = nn.Conv1D(
            self.hidden_dim,
            self.hidden_dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=self.hidden_dim,
            weight_attr=ParamAttr(initializer=KaimingNormal()),
            bias_attr=ParamAttr(initializer=Constant(0.0)),
        )
        self.channel_mixer = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim * 2),
            nn.GELU(),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
        )
        self.output_projection = _zero_linear(self.hidden_dim, self.sequence_dim)
        # The zero output projection preserves identity while keeping a trainable path.
        self.gamma = self.create_parameter(
            shape=[1], default_initializer=Constant(1.0))
        self.last_diagnostics = {}

    def forward(self, sequence: paddle.Tensor, high_res: paddle.Tensor) -> paddle.Tensor:
        if len(sequence.shape) != 3:
            raise ValueError(f"Expected sequence [B,T,D], got {sequence.shape}")
        if len(high_res.shape) != 4:
            raise ValueError(f"Expected high_res [B,C,H,W], got {high_res.shape}")
        if high_res.shape[1] != self.high_res_channels:
            raise ValueError(
                "high_res_channels must match the PACER high-resolution feature: "
                f"expected {self.high_res_channels}, got {high_res.shape[1]}"
            )
        if sequence.shape[2] != self.sequence_dim:
            raise ValueError(
                "sequence_dim must match the CTC encoder output: "
                f"expected {self.sequence_dim}, got {sequence.shape[2]}"
            )

        target_width = sequence.shape[1]
        resized = F.adaptive_avg_pool2d(
            high_res, [high_res.shape[2], target_width])
        row_logits = self.row_score(resized).squeeze(1)
        row_weights = F.softmax(row_logits, axis=1)
        row_features = paddle.sum(
            resized * row_weights.unsqueeze(1), axis=2)
        row_features = row_features.transpose([0, 2, 1])
        row_features = self.row_projection(row_features)

        hidden = self.sequence_projection(sequence + row_features)
        mixed = self.horizontal_mixer(hidden.transpose([0, 2, 1]))
        mixed = mixed.transpose([0, 2, 1])
        mixed = mixed + self.channel_mixer(mixed)
        correction = self.output_projection(mixed)
        output = sequence + self.gamma * correction

        self.last_diagnostics = {
            "row_entropy": -paddle.mean(
                paddle.sum(
                    row_weights * paddle.log(paddle.clip(row_weights, min=1e-8)),
                    axis=1,
                )
            ).detach(),
            "gamma": self.gamma.detach(),
        }
        return output
