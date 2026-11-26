"""MeterFlexModel: PacerLCNetV3 encoder + PARN neck + SP-MP decoder + frozen teacher anchor."""

from __future__ import annotations

import paddle
import yaml
from ppocr.modeling.architectures.base_model import BaseModel

from .losses.teacher import FrozenTeacherAnchor


class MeterFlexModel(BaseModel):
    """End-to-end MeterFlex architecture with optional training-only frozen teacher."""

    def __init__(self, config: dict) -> None:
        config = dict(config)
        teacher_cfg = dict(config.pop("Teacher", None) or {})
        super().__init__(config)
        self._teacher_ref = []  # kept outside Paddle's sublayer registry
        self._step = 0
        self.freeze_backbone_steps = 0
        self.attn_sigma = 1.0
        self.use_guidance = True
        self.mp_grad_start = int(teacher_cfg.get("mp_grad_start_step", 0))
        self.mp_grad_end = int(teacher_cfg.get("mp_grad_end_step", 0))

        if teacher_cfg:
            arch = yaml.safe_load(open(teacher_cfg["config"]))["Architecture"]
            teacher = FrozenTeacherAnchor(
                arch,
                teacher_cfg["checkpoint"],
                ctc_classes=int(teacher_cfg.get("ctc_classes", 11)),
                nrtr_classes=int(teacher_cfg.get("nrtr_classes", 14)),
            )
            self._teacher_ref.append(teacher)
            self.attn_sigma = float(teacher_cfg.get("attn_sigma", 1.0))
            self.use_guidance = bool(teacher_cfg.get("use_guidance", True))
            self.freeze_backbone_steps = int(teacher_cfg.get("freeze_backbone_steps", 0))
            if teacher_cfg.get("init_backbone", True):
                self.backbone.set_state_dict(teacher.model.backbone.state_dict())
            if teacher_cfg.get("init_head", True):
                self.head.init_from_teacher_head(teacher.model.head)
            mult = float(teacher_cfg.get("backbone_lr_mult", 1.0))
            if mult != 1.0:
                for param in self.backbone.parameters():
                    param.optimize_attr["learning_rate"] = mult

    @property
    def teacher(self):
        return self._teacher_ref[0] if self._teacher_ref else None

    def _mp_scale(self) -> float:
        if self.mp_grad_end <= self.mp_grad_start:
            return 1.0
        frac = (self._step - self.mp_grad_start) / float(self.mp_grad_end - self.mp_grad_start)
        return max(0.0, min(1.0, frac))

    def forward(self, x: paddle.Tensor, data=None) -> dict:
        if self.training:
            self.head.mp_grad_scale = self._mp_scale()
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
            label, length, valid_ratio = self.head.extract_targets(data)
            out["teacher"] = self.teacher.guidance(
                x, None, label, length, valid_ratio, attn_sigma=self.attn_sigma
            )
        self._step += 1
        return out
