"""FlexReader-G: guided CTC-free autoregressive recognition.

``FlexGuidedModel`` pairs a trainable backbone + ``FlexReaderAutoregressiveHead``
with a *frozen* B0 teacher (CTC + NRTR) that exists only while training. The
teacher is kept outside the Paddle module tree, so it is never saved, never
optimised and never present at inference.
"""

from __future__ import annotations

import paddle
import paddle.nn as nn
import paddle.nn.functional as F
import yaml
from ppocr.modeling.architectures.base_model import BaseModel

from .flex_teacher import FrozenB0Teacher


class FlexGuidedModel(BaseModel):
    def __init__(self, config):
        config = dict(config)
        teacher_cfg = config.pop("Teacher", None)
        super().__init__(config)
        self._teacher_ref = []  # plain list: not registered as a sublayer
        self._step = 0
        self.freeze_backbone_steps = 0
        self.attn_sigma = 1.0
        self.use_guidance = True

        if teacher_cfg:
            arch = yaml.safe_load(open(teacher_cfg["config"]))["Architecture"]
            teacher = FrozenB0Teacher(
                arch,
                teacher_cfg["checkpoint"],
                ctc_classes=int(teacher_cfg.get("ctc_classes", 11)),
                nrtr_classes=int(teacher_cfg.get("nrtr_classes", 14)))
            self._teacher_ref.append(teacher)
            self.attn_sigma = float(teacher_cfg.get("attn_sigma", 1.0))
            self.use_guidance = bool(teacher_cfg.get("use_guidance", True))
            self.freeze_backbone_steps = int(
                teacher_cfg.get("freeze_backbone_steps", 0))
            if teacher_cfg.get("init_backbone", True):
                state = teacher.model.backbone.state_dict()
                self.backbone.set_state_dict(state)
            mult = float(teacher_cfg.get("backbone_lr_mult", 1.0))
            if mult != 1.0:
                for param in self.backbone.parameters():
                    param.optimize_attr["learning_rate"] = mult

    @property
    def teacher(self):
        return self._teacher_ref[0] if self._teacher_ref else None

    def forward(self, x, data=None):
        frozen = self.training and self._step < self.freeze_backbone_steps
        if frozen:
            self.backbone.eval()
            with paddle.no_grad():
                feat = self.backbone(x)
        else:
            if self.training:
                self.backbone.train()
            feat = self.backbone(x)

        out = self.head(feat, targets=data)
        if not self.training:
            return out

        if self.teacher is not None and self.use_guidance:
            label, length, valid_ratio = self.head._read_targets(data)
            out["teacher"] = self.teacher.guidance(
                x, None, label, length, valid_ratio,
                attn_sigma=self.attn_sigma)
        self._step += 1
        return out


class FlexGuidedLoss(nn.Layer):
    """GT cross-entropy + NRTR logit KD + CTC-alignment attention guide + hint."""

    def __init__(self,
                 eps=0.1,
                 lambda_kd=0.5,
                 lambda_attn=0.5,
                 lambda_hint=0.1,
                 kd_temperature=2.0,
                 attn_layers=(-1,),
                 anneal_start_step=0,
                 anneal_end_step=0,
                 guide_floor=0.0,
                 **kwargs):
        super().__init__()
        self.eps = float(eps)
        self.lambda_kd = float(lambda_kd)
        self.lambda_attn = float(lambda_attn)
        self.lambda_hint = float(lambda_hint)
        self.tau = float(kd_temperature)
        self.attn_layers = list(attn_layers)
        self.anneal_start = int(anneal_start_step)
        self.anneal_end = int(anneal_end_step)
        self.floor = float(guide_floor)
        self._step = 0

    def guide_scale(self):
        if self.anneal_end <= self.anneal_start:
            return 1.0
        frac = (self._step - self.anneal_start) / float(
            self.anneal_end - self.anneal_start)
        return max(self.floor, min(1.0, 1.0 - frac))

    @staticmethod
    def _masked_mean(values, mask):
        mask = paddle.cast(mask, values.dtype)
        return (values * mask).sum() / paddle.maximum(
            mask.sum(), paddle.ones([], dtype=values.dtype))

    def forward(self, predicts, batch):
        logits = predicts["ar_logits"]
        label = paddle.cast(batch[1], "int64")
        length = paddle.cast(batch[2], "int64").reshape([-1])
        batch_size, steps, vocab = logits.shape
        positions = paddle.arange(steps, dtype="int64").reshape([1, -1])
        valid = positions <= length.reshape([-1, 1])  # chars + EOS
        clean = predicts.get("prefix_clean")
        clean_mask = paddle.cast(clean, "bool") if clean is not None else valid

        # ---- ground-truth next-token loss (label smoothing)
        target = paddle.clip(label[:, 1:steps + 1], min=0, max=vocab - 1)
        flat = logits.reshape([-1, vocab])
        flat_t = target.reshape([-1])
        log_p = F.log_softmax(flat, axis=-1)
        if self.eps > 0:
            one_hot = F.one_hot(flat_t, vocab).astype(flat.dtype)
            smooth = one_hot * (1 - self.eps) + (1 - one_hot) * self.eps / (
                vocab - 1)
            ce = -(smooth * log_p).sum(-1)
        else:
            ce = -paddle.take_along_axis(
                log_p, flat_t.unsqueeze(-1), axis=-1).squeeze(-1)
        gt_loss = self._masked_mean(ce.reshape([batch_size, steps]), valid)

        zero = paddle.zeros([], dtype=logits.dtype)
        kd_loss = attn_loss = hint_loss = zero
        scale = self.guide_scale()
        teacher = predicts.get("teacher")
        if teacher:
            t_logits = teacher["nrtr_logits"]
            used = min(steps, t_logits.shape[1])
            common = min(vocab, t_logits.shape[2])
            kd_mask = paddle.logical_and(
                valid[:, :used], clean_mask[:, :used])

            if self.lambda_kd > 0:
                s = logits[:, :used, :common] / self.tau
                q = F.softmax(t_logits[:, :used, :common] / self.tau, axis=-1)
                kl = (q * (paddle.log(paddle.clip(q, min=1e-8)) -
                           F.log_softmax(s, axis=-1))).sum(-1)
                kd_loss = self._masked_mean(kl, kd_mask) * (self.tau ** 2)

            if self.lambda_hint > 0:
                h_s = predicts["hint"][:, :used]
                h_t = teacher["nrtr_hidden"][:, :used]
                dim = h_t.shape[-1]
                h_s = F.layer_norm(h_s, [dim])
                h_t = F.layer_norm(h_t, [dim])
                hint_loss = self._masked_mean(
                    ((h_s - h_t) ** 2).mean(-1), kd_mask)

            if self.lambda_attn > 0 and predicts.get("cross_attn"):
                target_a = teacher["attn_target"]  # [B,N,T]
                chars = target_a.shape[1]
                weight = teacher["attn_weight"][:, :chars]
                char_mask = paddle.logical_and(
                    positions[:, :chars] < length.reshape([-1, 1]),
                    weight > 0.5)
                losses = []
                for idx in self.attn_layers:
                    attn = predicts["cross_attn"][idx][:, :chars, :]
                    if attn.shape[-1] != target_a.shape[-1]:
                        raise ValueError(
                            "student attention length {} != teacher "
                            "alignment length {}".format(
                                attn.shape[-1], target_a.shape[-1]))
                    kl_a = (target_a * (
                        paddle.log(paddle.clip(target_a, min=1e-8)) -
                        paddle.log(paddle.clip(attn, min=1e-8)))).sum(-1)
                    losses.append(self._masked_mean(kl_a, char_mask))
                attn_loss = sum(losses) / len(losses)

        total = gt_loss + scale * (self.lambda_kd * kd_loss +
                                   self.lambda_attn * attn_loss +
                                   self.lambda_hint * hint_loss)
        self._step += 1
        return {
            "loss": total,
            "gt_loss": gt_loss,
            "kd_loss": kd_loss,
            "attn_loss": attn_loss,
            "hint_loss": hint_loss,
            "guide_scale": paddle.full([], scale, dtype=logits.dtype),
        }
