"""MeterFlex training objective: multi-head label-smoothed CE + annealed teacher KD & hint."""

from __future__ import annotations

import paddle
import paddle.nn as nn
import paddle.nn.functional as F


class MeterFlexLoss(nn.Layer):
    """Multi-head CE over SP-MP heads plus annealed teacher KL, LN0 hint, and optional attn guide."""

    def __init__(
        self,
        eps: float = 0.1,
        lambda_kd: float = 0.5,
        lambda_attn: float = 0.0,
        lambda_hint: float = 0.1,
        kd_temperature: float = 2.0,
        attn_layers=(-1,),
        attn_substring: int = 3,
        mp_loss_weights=(1.0, 0.5, 0.5),
        anneal_start_step: int = 0,
        anneal_end_step: int = 0,
        guide_floor: float = 0.0,
        **kwargs,
    ) -> None:
        super().__init__()
        self.eps = float(eps)
        self.lambda_kd = float(lambda_kd)
        self.lambda_attn = float(lambda_attn)
        self.lambda_hint = float(lambda_hint)
        self.tau = float(kd_temperature)
        self.attn_layers = list(attn_layers)
        self.substring = int(attn_substring)
        self.mp_w = [float(v) for v in mp_loss_weights]
        self.anneal_start = int(anneal_start_step)
        self.anneal_end = int(anneal_end_step)
        self.floor = float(guide_floor)
        self._step = 0

    def anneal_scale(self) -> float:
        if self.anneal_end <= self.anneal_start:
            return 1.0
        frac = (self._step - self.anneal_start) / float(self.anneal_end - self.anneal_start)
        return max(self.floor, min(1.0, 1.0 - frac))

    @staticmethod
    def _masked_mean(values: paddle.Tensor, mask: paddle.Tensor) -> paddle.Tensor:
        mask = paddle.cast(mask, values.dtype)
        return (values * mask).sum() / paddle.maximum(mask.sum(), paddle.ones([], dtype=values.dtype))

    def _head_ce(self, logits: paddle.Tensor, label: paddle.Tensor, length: paddle.Tensor, head_idx: int):
        batch, steps, vocab = logits.shape
        padded = paddle.concat([label, paddle.zeros([batch, head_idx], dtype=label.dtype)], axis=1)
        target = paddle.clip(padded[:, head_idx:head_idx + steps], min=0, max=vocab - 1)
        pos = paddle.arange(steps, dtype="int64").reshape([1, -1])
        valid = pos <= (length.reshape([-1, 1]) - head_idx + 1)
        flat = logits.reshape([-1, vocab])
        flat_t = target.reshape([-1])
        log_p = F.log_softmax(flat, axis=-1)
        if self.eps > 0:
            oh = F.one_hot(flat_t, vocab).astype(flat.dtype)
            sm = oh * (1 - self.eps) + (1 - oh) * self.eps / (vocab - 1)
            ce = -(sm * log_p).sum(-1)
        else:
            ce = -paddle.take_along_axis(log_p, flat_t.unsqueeze(-1), axis=-1).squeeze(-1)
        return self._masked_mean(ce.reshape([batch, steps]), valid), valid

    def forward(self, predicts: dict, batch) -> dict:
        logits1 = predicts["ar_logits"]
        label = paddle.cast(batch[1], "int64")
        length = paddle.cast(batch[2], "int64").reshape([-1])
        steps = logits1.shape[1]
        pos = paddle.arange(steps, dtype="int64").reshape([1, -1])
        clean = predicts.get("prefix_clean")
        zero = paddle.zeros([], dtype=logits1.dtype)

        gt1, valid1 = self._head_ce(logits1, label, length, 1)
        gt_total = self.mp_w[0] * gt1
        mp_terms = []
        for n, logits in enumerate(predicts.get("mp_logits", []), start=2):
            ce, _ = self._head_ce(logits, label, length, n)
            gt_total = gt_total + self.mp_w[n - 1] * ce
            mp_terms.append(ce)

        kd_loss = attn_loss = hint_loss = zero
        scale = self.anneal_scale()
        teacher = predicts.get("teacher")
        if teacher:
            kd_mask = valid1 if clean is None else paddle.logical_and(valid1, paddle.cast(clean, "bool"))
            t_logits = teacher["nrtr_logits"]
            used = min(steps, t_logits.shape[1])
            common = min(logits1.shape[2], t_logits.shape[2])
            if self.lambda_kd > 0:
                s = logits1[:, :used, :common] / self.tau
                q = F.softmax(t_logits[:, :used, :common] / self.tau, axis=-1)
                kl = (q * (paddle.log(paddle.clip(q, min=1e-8)) - F.log_softmax(s, axis=-1))).sum(-1)
                kd_loss = self._masked_mean(kl, kd_mask[:, :used]) * (self.tau ** 2)
            if self.lambda_hint > 0:
                dim = teacher["nrtr_hidden"].shape[-1]
                h_s = F.layer_norm(predicts["hidden"][:, :used], [dim])
                h_t = F.layer_norm(teacher["nrtr_hidden"][:, :used], [dim])
                hint_loss = self._masked_mean(((h_s - h_t) ** 2).mean(-1), kd_mask[:, :used])
            if self.lambda_attn > 0 and predicts.get("cross_attn"):
                target_a = teacher["attn_target"]
                chars = target_a.shape[1]
                lw = self.substring
                if lw > 1:
                    pad = paddle.zeros([target_a.shape[0], lw - 1, target_a.shape[2]], dtype=target_a.dtype)
                    padded = paddle.concat([target_a, pad], axis=1)
                    union = sum(padded[:, k:k + chars, :] for k in range(lw))
                    target_a = union / paddle.clip(union.sum(-1, keepdim=True), min=1e-8)
                weight = teacher["attn_weight"][:, :chars]
                char_mask = paddle.logical_and(pos[:, :chars] < length.reshape([-1, 1]), weight > 0.5)
                losses = []
                for idx in self.attn_layers:
                    attn = predicts["cross_attn"][idx][:, :chars, :]
                    kl_a = (target_a * (
                        paddle.log(paddle.clip(target_a, min=1e-8)) - paddle.log(paddle.clip(attn, min=1e-8))
                    )).sum(-1)
                    losses.append(self._masked_mean(kl_a, char_mask))
                attn_loss = sum(losses) / len(losses)

        total = gt_total + scale * (
            self.lambda_kd * kd_loss + self.lambda_attn * attn_loss + self.lambda_hint * hint_loss
        )
        self._step += 1
        out = {
            "loss": total,
            "gt_loss": gt1,
            "kd_loss": kd_loss,
            "attn_loss": attn_loss,
            "hint_loss": hint_loss,
            "guide_scale": paddle.full([], scale, dtype=logits1.dtype),
        }
        for n, ce in enumerate(mp_terms, start=2):
            out[f"mp{n}_loss"] = ce
        return out
