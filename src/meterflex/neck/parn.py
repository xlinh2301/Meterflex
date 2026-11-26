"""Physical-Aware Residual Neck (PARN) for MeterFlex.

Refines the projected sequence memory ``M`` by pairing column-wise vertical
row attention over an unpooled intermediate feature map ``H`` (12 rows) with
a 1D depthwise-convolutional horizontal sequence mixer and residual MLP,
injected through a zero-initialised output projection scaled by ``gamma``.
"""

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
    """Zero-initialised residual sequence-refinement neck (PARN)."""

    def __init__(
        self,
        sequence_dim: int,
        high_res_channels: int,
        hidden_dim: int = 64,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be positive and odd, got {kernel_size}")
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
        self.gamma = self.create_parameter(shape=[1], default_initializer=Constant(1.0))
        self.last_diagnostics = {}

    def compute_row_attention(self, high_res: paddle.Tensor, target_width: int) -> tuple[paddle.Tensor, paddle.Tensor]:
        """Compute permutation-invariant column descriptors via vertical row attention."""
        resized = F.adaptive_avg_pool2d(high_res, [high_res.shape[2], target_width])
        row_logits = self.row_score(resized).squeeze(1)
        row_weights = F.softmax(row_logits, axis=1)
        row_features = paddle.sum(resized * row_weights.unsqueeze(1), axis=2)
        row_features = self.row_projection(row_features.transpose([0, 2, 1]))
        return row_features, row_weights

    def forward_1d_only(self, sequence: paddle.Tensor, high_res: paddle.Tensor | None = None) -> paddle.Tensor:
        """1D-Mixer-Only forward path (vertical row attention disabled, r = 0)."""
        hidden = self.sequence_projection(sequence)
        mixed = self.horizontal_mixer(hidden.transpose([0, 2, 1])).transpose([0, 2, 1])
        mixed = mixed + self.channel_mixer(mixed)
        return sequence + self.gamma * self.output_projection(mixed)

    def forward(self, sequence: paddle.Tensor, high_res: paddle.Tensor) -> paddle.Tensor:
        if len(sequence.shape) != 3:
            raise ValueError(f"Expected sequence [B,T,D], got {sequence.shape}")
        if len(high_res.shape) != 4:
            raise ValueError(f"Expected high_res [B,C,H,W], got {high_res.shape}")
        if high_res.shape[1] != self.high_res_channels:
            raise ValueError(
                f"high_res_channels mismatch: expected {self.high_res_channels}, got {high_res.shape[1]}"
            )
        if sequence.shape[2] != self.sequence_dim:
            raise ValueError(
                f"sequence_dim mismatch: expected {self.sequence_dim}, got {sequence.shape[2]}"
            )

        row_features, row_weights = self.compute_row_attention(high_res, sequence.shape[1])
        hidden = self.sequence_projection(sequence + row_features)
        mixed = self.horizontal_mixer(hidden.transpose([0, 2, 1])).transpose([0, 2, 1])
        mixed = mixed + self.channel_mixer(mixed)
        output = sequence + self.gamma * self.output_projection(mixed)

        self.last_diagnostics = {
            "row_entropy": -paddle.mean(
                paddle.sum(row_weights * paddle.log(paddle.clip(row_weights, min=1e-8)), axis=1)
            ).detach(),
            "gamma": self.gamma.detach(),
        }
        return output
