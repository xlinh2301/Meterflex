"""PACER local evidence fusion with the PP-OCRv4 CTC/NRTR heads retained."""

import math

import paddle
import paddle.nn as nn
import paddle.nn.functional as F
from paddle.nn.initializer import Constant, Normal

from ppocr.modeling.heads.rec_multi_head import MultiHead
from architectures.pacer_net_v2 import PARNResidualNeck


class PacerMultiHead(MultiHead):
    """PP-OCRv4 MultiHead with an optional local feature branch before CTC.

    ``pacer_mode`` is one of:
      * ``none``: valid-width control; no local evidence is fused (B0V).
      * ``broadcast``: capacity-matched control; globally pooled high-res evidence.
      * ``aligned``: high-res evidence aligned to each CTC timestep (B2).
      * ``pitch``: learned pitch-conditioned multi-point sampling (B3/B4).

    All arms instantiate the same pitch sampler, evidence projection and gate,
    so parameter counts match among PACER arms. Only B4 enables gated fusion.
    The inherited CTC and NRTR module names remain unchanged for checkpoint load.
    """

    def __init__(self, in_channels, out_channels_list, pacer_mode="pitch",
                 pacer_input_channels=128, pitch_min=6.0, pitch_max=40.0,
                 gate_fusion=False, mask_invalid_timesteps=True,
                 neck_mode="none", parn_hidden_dim=64,
                 parn_kernel_size=3, **kwargs):
        super().__init__(in_channels, out_channels_list, **kwargs)
        if pacer_mode not in {"none", "broadcast", "aligned", "pitch"}:
            raise ValueError(f"Unsupported pacer_mode={pacer_mode!r}")
        if neck_mode not in {"none", "parn", "race"}:
            raise ValueError(f"Unsupported neck_mode={neck_mode!r}")
        self.pacer_mode = pacer_mode
        self.neck_mode = str(neck_mode)
        self.gate_fusion = bool(gate_fusion)
        self.mask_invalid_timesteps = bool(mask_invalid_timesteps)
        self.pitch_min = float(pitch_min)
        self.pitch_max = float(pitch_max)
        if not self.pitch_min < self.pitch_max:
            raise ValueError("pitch_min must be less than pitch_max")

        dim = int(self.ctc_encoder.out_channels)
        self.pacer_input_channels = int(pacer_input_channels)
        self.local_projection = nn.Conv1D(
            self.pacer_input_channels, dim, kernel_size=1,
            weight_attr=Normal(mean=0.0, std=0.02),
            bias_attr=Constant(value=0.0))
        self.point_score = nn.Linear(dim, 1)
        nn.initializer.Constant(0.0)(self.point_score.weight)
        nn.initializer.Constant(0.0)(self.point_score.bias)

        self.pitch_body = nn.Sequential(
            nn.Conv1D(int(pacer_input_channels), 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1D(64, 1, kernel_size=1))
        # Initialize to an interior pitch (18 feature cells), while allowing
        # CTC gradients to move it. This is a neutral geometric initialization,
        # not a target-derived character count.
        p0 = (18.0 - self.pitch_min) / (self.pitch_max - self.pitch_min)
        p0 = min(max(p0, 1e-4), 1.0 - 1e-4)
        self.pitch_body[-1].weight.set_value(
            paddle.zeros_like(self.pitch_body[-1].weight))
        self.pitch_body[-1].bias.set_value(
            paddle.full_like(self.pitch_body[-1].bias,
                             math.log(p0 / (1.0 - p0))))

        self.local_scale = self.create_parameter(
            shape=[1], default_initializer=Constant(value=0.1))
        self.gate = nn.Linear(dim * 2, 1)
        nn.initializer.Constant(0.0)(self.gate.weight)
        nn.initializer.Constant(-2.0)(self.gate.bias)

        self.base_offsets = (-0.4, -0.2, 0.0, 0.2, 0.4)
        self.num_points = len(self.base_offsets)
        self.last_pacer_diagnostics = {}
        if self.neck_mode == "parn":
            self.parn = PARNResidualNeck(
                sequence_dim=dim,
                high_res_channels=self.pacer_input_channels,
                hidden_dim=int(parn_hidden_dim),
                kernel_size=int(parn_kernel_size),
            )
        elif self.neck_mode == "race":
            from pacer_backbone.modeling.race_module import ResolutionAdaptiveCharacterEvidence
            self.race = ResolutionAdaptiveCharacterEvidence(
                in_channels=self.pacer_input_channels,
                out_channels=dim,
                use_grn=True,
            )

    @staticmethod
    def _sample_sequence(sequence, coords):
        """Sample [B,C,W] at per-image x coordinates [B,T] or [B,T,K]."""
        width = sequence.shape[-1]
        if len(coords.shape) == 2:
            x = coords
            grid_shape = [coords.shape[0], 1, coords.shape[1], 2]
        else:
            x = coords.reshape([coords.shape[0], -1])
            grid_shape = [coords.shape[0], 1, x.shape[1], 2]
        x_norm = 2.0 * x / float(max(width - 1, 1)) - 1.0
        y_norm = paddle.zeros_like(x_norm)
        grid = paddle.stack([x_norm, y_norm], axis=-1).reshape(grid_shape)
        sampled = F.grid_sample(
            sequence.unsqueeze(2), grid, mode="bilinear",
            padding_mode="border", align_corners=True)
        sampled = sampled.squeeze(2)
        if len(coords.shape) == 3:
            sampled = sampled.reshape([
                coords.shape[0], sequence.shape[1], coords.shape[1], coords.shape[2]])
        return sampled

    @staticmethod
    def _valid_geometry(high_res, time_steps, valid_ratio):
        """Return valid CTC steps, visible feature width, centers and mask."""
        batch, _, _, width = high_res.shape
        if valid_ratio is None:
            ratio = paddle.ones([batch], dtype="float32")
        else:
            ratio = paddle.to_tensor(
                valid_ratio, dtype="float32", place=high_res.place).reshape([-1])
            ratio = paddle.clip(ratio, min=1.0 / float(time_steps), max=1.0)
        steps = paddle.clip(
            paddle.ceil(ratio * float(time_steps)).astype("int64"),
            min=1, max=time_steps)
        valid_width = paddle.maximum(ratio * float(width), paddle.ones_like(ratio))
        t = paddle.arange(time_steps, dtype="float32").reshape([1, time_steps])
        steps_f = steps.astype("float32").reshape([-1, 1])
        centers = (t + 0.5) * (valid_width.reshape([-1, 1]) / steps_f) - 0.5
        active = t < steps_f
        return steps, valid_width, centers, active

    def _pitch_samples(self, sequence, time_steps, valid_width, centers, active):
        batch, channels, width = sequence.shape
        pitch_map = self.pitch_body(sequence)
        pitch_logits = self._sample_sequence(pitch_map, centers)[:, 0, :]
        pitch = self.pitch_min + (self.pitch_max - self.pitch_min) * F.sigmoid(
            pitch_logits)
        offsets = paddle.to_tensor(
            self.base_offsets, dtype="float32", place=sequence.place)
        coords = centers.unsqueeze(-1) + pitch.unsqueeze(-1) * offsets.reshape([1, 1, -1])
        max_x = paddle.maximum(valid_width - 1.0, paddle.zeros_like(valid_width))
        oob = paddle.logical_or(
            coords < 0.0, coords > max_x.reshape([-1, 1, 1]))
        coords = paddle.minimum(
            paddle.maximum(coords, paddle.zeros_like(coords)),
            max_x.reshape([-1, 1, 1]))

        sampled = self._sample_sequence(sequence, coords)
        sampled = sampled.reshape([batch, channels, time_steps * self.num_points])
        projected = self.local_projection(sampled)
        projected = projected.reshape(
            [batch, self.ctc_encoder.out_channels, time_steps,
             self.num_points]).transpose([0, 2, 3, 1])
        logits = self.point_score(projected).squeeze(-1)
        weights = F.softmax(logits, axis=-1)
        local = paddle.sum(projected * weights.unsqueeze(-1), axis=2)
        entropy = -paddle.sum(
            weights * paddle.log(paddle.clip(weights, min=1e-8)), axis=-1)
        active_f = paddle.cast(active, "float32")
        denom = paddle.sum(active_f).clip(min=1.0)
        pitch_mean = paddle.sum(pitch * active_f) / denom
        pitch_var = paddle.sum(paddle.square(pitch - pitch_mean) * active_f) / denom
        self.last_pacer_diagnostics = {
            "pitch_mean": pitch_mean.detach(),
            "pitch_std": paddle.sqrt(pitch_var + 1e-12).detach(),
            "sample_oob_fraction": (
                paddle.sum(paddle.cast(oob, "float32") * active_f.unsqueeze(-1)) /
                (denom * float(self.num_points))).detach(),
            "point_entropy": (paddle.sum(entropy * active_f) / denom).detach(),
            "point_spread_mean": (
                paddle.sum((paddle.max(coords, axis=-1) -
                            paddle.min(coords, axis=-1)) * active_f) / denom).detach(),
        }
        return local

    def _local_evidence(self, high_res, time_steps, valid_ratio):
        batch, channels, height, width = high_res.shape
        if high_res.shape[1] != self.pacer_input_channels:
            raise ValueError(
                "pacer_input_channels must match high_res channels: "
                f"expected {self.pacer_input_channels}, got {high_res.shape[1]}"
            )
        sequence = paddle.mean(high_res, axis=2)
        steps, valid_width, centers, active = self._valid_geometry(
            high_res, time_steps, valid_ratio)
        if self.pacer_mode == "none":
            local = paddle.zeros(
                [batch, time_steps, self.ctc_encoder.out_channels],
                dtype=high_res.dtype)
        elif self.pacer_mode == "pitch":
            local = self._pitch_samples(
                sequence, time_steps, valid_width, centers, active)
        elif self.pacer_mode == "broadcast":
            x = paddle.arange(width, dtype="float32").reshape([1, 1, width])
            mask = paddle.cast(x < valid_width.reshape([-1, 1, 1]), sequence.dtype)
            pooled = paddle.sum(sequence * mask, axis=2, keepdim=True)
            pooled = pooled / paddle.sum(mask, axis=2, keepdim=True).clip(min=1.0)
            local = self.local_projection(
                pooled.expand([batch, channels, time_steps])).transpose([0, 2, 1])
        else:  # B2 aligned high-resolution feature path.
            min_x = paddle.zeros_like(valid_width.reshape([-1, 1]))
            x = paddle.minimum(
                paddle.maximum(centers, paddle.zeros_like(centers)),
                paddle.maximum(valid_width.reshape([-1, 1]) - 1.0, min_x))
            sampled = self._sample_sequence(sequence, x)
            local = self.local_projection(sampled).transpose([0, 2, 1])

        if self.pacer_mode != "pitch":
            self.last_pacer_diagnostics = {
                "pitch_mean": paddle.full([], float("nan"), dtype="float32"),
                "pitch_std": paddle.full([], float("nan"), dtype="float32"),
                "sample_oob_fraction": paddle.zeros([], dtype="float32"),
                "point_entropy": paddle.full([], float("nan"), dtype="float32"),
                "point_spread_mean": paddle.zeros([], dtype="float32"),
            }
        return local, steps

    @staticmethod
    def _blank_invalid_steps(predictions, valid_steps, probabilities):
        def mask_one(value):
            batch, time_steps, classes = value.shape
            t = paddle.arange(time_steps, dtype="int64").reshape([1, time_steps])
            invalid = t >= valid_steps.reshape([-1, 1])
            if probabilities:
                blank = paddle.concat([
                    paddle.ones([1], dtype=value.dtype),
                    paddle.zeros([classes - 1], dtype=value.dtype)])
            else:
                blank = paddle.concat([
                    paddle.zeros([1], dtype=value.dtype),
                    paddle.full([classes - 1], -1e4, dtype=value.dtype)])
            blank = blank.reshape([1, 1, classes]).expand([batch, time_steps, classes])
            return paddle.where(invalid.unsqueeze(-1), blank, value)

        if isinstance(predictions, tuple):
            return (predictions[0], mask_one(predictions[-1]))
        if isinstance(predictions, list):
            return [*predictions[:-1], mask_one(predictions[-1])]
        return mask_one(predictions)

    def forward(self, x, targets=None):
        if not isinstance(x, dict) or "semantic" not in x or "high_res" not in x:
            raise TypeError("PacerMultiHead expects semantic/high_res feature maps")
        semantic, high_res = x["semantic"], x["high_res"]
        if self.use_pool:
            raise ValueError("PACER expects use_pool=false, as in PP-OCRv4 config")
        valid_ratio = None
        if isinstance(targets, (list, tuple)):
            # PaddleOCR passes batch[1:] to BaseModel, so the usual target
            # layout is [label_ctc, label_gtc, length, valid_ratio]. Also
            # accept callers that pass the complete five-field data batch.
            if len(targets) >= 5:
                valid_ratio = targets[4]
            elif len(targets) >= 4:
                valid_ratio = targets[3]
        elif isinstance(targets, dict):
            valid_ratio = targets.get("valid_ratio")
        global_features = self.ctc_encoder(semantic)
        if self.neck_mode == "parn":
            global_features = self.parn(global_features, high_res)
            self.last_pacer_diagnostics.update(self.parn.last_diagnostics)
        elif self.neck_mode == "race":
            global_features = self.race(global_features, high_res)
        parn_diagnostics = dict(self.last_pacer_diagnostics)
        local_features, valid_steps = self._local_evidence(
            high_res, global_features.shape[1], valid_ratio)
        if parn_diagnostics:
            self.last_pacer_diagnostics.update(parn_diagnostics)
        if self.pacer_mode == "none":
            fused = global_features
            self.last_pacer_diagnostics["gate_mean"] = paddle.zeros(
                [], dtype=global_features.dtype)
        elif self.gate_fusion:
            gate = F.sigmoid(self.gate(
                paddle.concat([global_features, local_features], axis=-1)))
            fused = global_features + gate * local_features
            self.last_pacer_diagnostics["gate_mean"] = paddle.mean(gate).detach()
        else:
            fused = global_features + self.local_scale * local_features
            self.last_pacer_diagnostics["gate_mean"] = paddle.mean(
                self.local_scale).detach()

        ctc_out = self.ctc_head(fused, targets)
        if self.mask_invalid_timesteps and valid_ratio is not None:
            ctc_out = self._blank_invalid_steps(
                ctc_out, valid_steps, probabilities=not self.training)
        head_out = {"ctc": ctc_out, "ctc_neck": fused}
        if not self.training:
            return ctc_out
        if self.gtc_head == "sar":
            head_out["sar"] = self.sar_head(semantic, targets[1:])
        else:
            head_out["nrtr"] = self.gtc_head(
                self.before_gtc(semantic), targets[1:])
        return head_out
