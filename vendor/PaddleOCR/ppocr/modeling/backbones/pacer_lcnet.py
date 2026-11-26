"""Multi-scale wrapper around PaddleOCR PPLCNetV3 with zero-init residual adapters."""

import paddle
import paddle.nn as nn
import paddle.nn.functional as F
from paddle import ParamAttr
from paddle.nn.initializer import Constant, KaimingNormal
from paddle.regularizer import L2Decay

from ppocr.modeling.backbones.rec_lcnetv3 import PPLCNetV3


def _zero_conv1x1(in_ch, out_ch, has_bias=True):
    return nn.Conv2D(
        in_ch,
        out_ch,
        kernel_size=1,
        stride=1,
        padding=0,
        weight_attr=ParamAttr(initializer=Constant(0.0)),
        bias_attr=ParamAttr(initializer=Constant(0.0)) if has_bias else False,
    )


def _kaiming_conv(in_ch, out_ch, kernel_size=1, padding=0, groups=1):
    return nn.Conv2D(
        in_ch,
        out_ch,
        kernel_size=kernel_size,
        stride=1,
        padding=padding,
        groups=groups,
        weight_attr=ParamAttr(initializer=KaimingNormal()),
        bias_attr=False,
    )


def _bn(ch):
    return nn.BatchNorm2D(
        ch,
        weight_attr=ParamAttr(initializer=Constant(1.0), regularizer=L2Decay(0.0)),
        bias_attr=ParamAttr(initializer=Constant(0.0), regularizer=L2Decay(0.0)),
    )


class PacerBlockAdapter(nn.Layer):
    """Zero-initialized residual adapter attached after an LCNetV3Block.

    Supported modes:
      * none: Identity (E0 / B4).
      * star: Zero-init Star Channel Mixer (E1, CVPR 2024 StarNet).
      * inception_dw: Zero-init Anisotropic Strip DWConv 1xK + Kx1 (E2, CVPR 2024 InceptionNeXt).
      * coord_att: Zero-init Coordinate Attention residual (E3, CVPR 2021).
      * star_inception: Anisotropic Spatial-Gated Star Mixer (E4).
      * mlp_control: Capacity-matched additive non-Star control (E6).
    """

    VALID_MODES = {
        "none",
        "star",
        "inception_dw",
        "coord_att",
        "star_inception",
        "mlp_control",
    }

    def __init__(self, channels, mode="none", ratio=0.5, kw_horiz=7, kh_vert=5):
        super().__init__()
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported adapter mode={mode!r}")
        self.mode = mode
        self.channels = int(channels)
        if mode == "none":
            return

        hidden = max(32, int(round(self.channels * float(ratio) / 8.0)) * 8)

        if mode in {"star", "mlp_control"}:
            self.branch_a = nn.Sequential(_kaiming_conv(self.channels, hidden, 1), _bn(hidden))
            self.branch_b = nn.Sequential(_kaiming_conv(self.channels, hidden, 1), _bn(hidden))
            self.act = nn.GELU()
            self.proj_out = _zero_conv1x1(hidden, self.channels, has_bias=True)

        elif mode == "inception_dw":
            pad_w = (int(kw_horiz) - 1) // 2
            pad_h = (int(kh_vert) - 1) // 2
            self.dw_h = nn.Sequential(
                _kaiming_conv(
                    self.channels,
                    self.channels,
                    kernel_size=(1, int(kw_horiz)),
                    padding=(0, pad_w),
                    groups=self.channels,
                ),
                _bn(self.channels),
            )
            self.dw_v = nn.Sequential(
                _kaiming_conv(
                    self.channels,
                    self.channels,
                    kernel_size=(int(kh_vert), 1),
                    padding=(pad_h, 0),
                    groups=self.channels,
                ),
                _bn(self.channels),
            )
            self.act = nn.GELU()
            self.proj_out = _zero_conv1x1(self.channels, self.channels, has_bias=True)

        elif mode == "coord_att":
            mid = max(16, self.channels // 4)
            self.conv_reduce = nn.Sequential(
                _kaiming_conv(self.channels, mid, 1),
                _bn(mid),
                nn.Hardswish(),
            )
            self.conv_h = nn.Conv2D(
                mid,
                self.channels,
                kernel_size=1,
                weight_attr=ParamAttr(initializer=KaimingNormal()),
                bias_attr=ParamAttr(initializer=Constant(0.0)),
            )
            self.conv_w = nn.Conv2D(
                mid,
                self.channels,
                kernel_size=1,
                weight_attr=ParamAttr(initializer=KaimingNormal()),
                bias_attr=ParamAttr(initializer=Constant(0.0)),
            )
            self.gamma = self.create_parameter(
                shape=[1, self.channels, 1, 1],
                default_initializer=Constant(0.0),
            )

        elif mode == "star_inception":
            pad_w = (int(kw_horiz) - 1) // 2
            pad_h = (int(kh_vert) - 1) // 2
            self.dw_h = nn.Sequential(
                _kaiming_conv(
                    self.channels,
                    self.channels,
                    kernel_size=(1, int(kw_horiz)),
                    padding=(0, pad_w),
                    groups=self.channels,
                ),
                _bn(self.channels),
            )
            self.dw_v = nn.Sequential(
                _kaiming_conv(
                    self.channels,
                    self.channels,
                    kernel_size=(int(kh_vert), 1),
                    padding=(pad_h, 0),
                    groups=self.channels,
                ),
                _bn(self.channels),
            )
            self.branch_a = nn.Sequential(_kaiming_conv(self.channels, hidden, 1), _bn(hidden))
            self.branch_b = nn.Sequential(_kaiming_conv(self.channels, hidden, 1), _bn(hidden))
            self.act = nn.GELU()
            self.proj_out = _zero_conv1x1(hidden, self.channels, has_bias=True)

    def forward(self, y):
        if self.mode == "none":
            return y
        if self.mode == "star":
            z = self.act(self.branch_a(y)) * self.branch_b(y)
            return y + self.proj_out(z)
        if self.mode == "mlp_control":
            z = self.act(self.branch_a(y)) + self.branch_b(y)
            return y + self.proj_out(z)
        if self.mode == "inception_dw":
            z = self.act(self.dw_h(y) + self.dw_v(y))
            return y + self.proj_out(z)
        if self.mode == "coord_att":
            b, c, h, w = y.shape
            x_h = F.adaptive_avg_pool2d(y, [h, 1])
            x_w = F.adaptive_avg_pool2d(y, [1, w]).transpose([0, 1, 3, 2])
            cat = paddle.concat([x_h, x_w], axis=2)
            cat = self.conv_reduce(cat)
            f_h, f_w = paddle.split(cat, [h, w], axis=2)
            f_w = f_w.transpose([0, 1, 3, 2])
            a_h = F.sigmoid(self.conv_h(f_h))
            a_w = F.sigmoid(self.conv_w(f_w))
            return y + self.gamma * (y * a_h * a_w)
        if self.mode == "star_inception":
            spatial = self.dw_h(y) + self.dw_v(y)
            z = self.act(self.branch_a(spatial)) * self.branch_b(y)
            return y + self.proj_out(z)
        return y


class PacerLCNetV3(PPLCNetV3):
    """Return PP-OCRv4 semantic features plus an intermediate high-resolution map.

    The stage layout and parameter names are inherited from PPLCNetV3, so all
    original backbone weights load by name. Optional zero-initialized residual
    adapters can be attached per block in blocks4 and/or blocks5.
    """

    def __init__(
        self,
        scale=0.95,
        adapter_mode="none",
        adapter_stages=("blocks4", "blocks5"),
        adapter_ratio=0.5,
        inception_kernels=(7, 5),
        **kwargs,
    ):
        super().__init__(scale=scale, det=False, **kwargs)
        self.out_channels = self.out_channels
        self.highres_channels = self.make_channel(128 * scale)
        self.adapter_mode = str(adapter_mode)
        self.adapter_stages = tuple(adapter_stages)
        kw_horiz, kh_vert = int(inception_kernels[0]), int(inception_kernels[1])

        c4 = self.make_channel(128 * scale)
        c5 = self.make_channel(256 * scale)
        mode4 = self.adapter_mode if "blocks4" in self.adapter_stages else "none"
        mode5 = self.adapter_mode if "blocks5" in self.adapter_stages else "none"

        self.adapters4 = nn.LayerList([
            PacerBlockAdapter(c4, mode=mode4, ratio=adapter_ratio, kw_horiz=kw_horiz, kh_vert=kh_vert)
            for _ in range(len(self.blocks4))
        ])
        self.adapters5 = nn.LayerList([
            PacerBlockAdapter(c5, mode=mode5, ratio=adapter_ratio, kw_horiz=kw_horiz, kh_vert=kh_vert)
            for _ in range(len(self.blocks5))
        ])

    @staticmethod
    def make_channel(value):
        divisor = 16
        value = int(value + divisor / 2) // divisor * divisor
        return max(divisor, value)

    def forward(self, x):
        x = self.conv1(x)
        x = self.blocks2(x)
        x = self.blocks3(x)
        for blk, adapter in zip(self.blocks4, self.adapters4):
            x = adapter(blk(x))
        high_res = x
        for blk, adapter in zip(self.blocks5, self.adapters5):
            x = adapter(blk(x))
        x = self.blocks6(x)
        if self.training:
            semantic = F.adaptive_avg_pool2d(x, [1, 40])
        else:
            semantic = F.avg_pool2d(x, [3, 2])
        return {"semantic": semantic, "high_res": high_res}
