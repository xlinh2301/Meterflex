"""One-to-Many Multi-branch Loss for FlexReader (arXiv:2610.41426).

Paper: 'FlexReader: Towards Adaptive Decoding Paths for Efficient Arbitrary-Length Scene Text Recognition'
Objective: Supervises L parallel branches across all sequence positions simultaneously.
"""

from __future__ import annotations

import paddle
import paddle.nn as nn
import paddle.nn.functional as F


class FlexReaderLoss(nn.Layer):
    """One-to-Many Multi-Branch Loss with Label Smoothing."""

    def __init__(self, eps: float = 0.1, smoothing: bool = True, **kwargs):
        super().__init__()
        self.eps = eps
        self.smoothing = smoothing

    def forward(self, branch_logits_list: list[paddle.Tensor], batch: list) -> dict[str, paddle.Tensor]:
        """
        Args:
            branch_logits_list: list of L tensors, each [B, T_in, vocab_size]
            batch: [image, label_ctc, label_gtc, length, valid_ratio, ...]
                   where label_gtc is at index 1 or 2 depending on MultiLoss slicing.
        """
        # MultiLoss passes batch[:1] + batch[2:], so:
        # batch[0] = image
        # batch[1] = label_gtc [B, max_len]
        # batch[2] = lengths [B]
        label_gtc = None
        lengths = None
        for item in batch:
            if item is not None and hasattr(item, "ndim"):
                if item.ndim == 2 and item.dtype in (paddle.int64, paddle.int32):
                    label_gtc = item
                elif item.ndim == 1 and item.dtype in (paddle.int64, paddle.int32):
                    lengths = item
        if label_gtc is None:
            label_gtc = batch[1]
        if lengths is None:
            lengths = paddle.cast(batch[2], "int64")
        else:
            lengths = paddle.cast(lengths, "int64")

        total_loss = 0.0
        total_valid = 0.0

        num_branches = len(branch_logits_list)
        if num_branches == 0 or len(branch_logits_list[0]) == 0:
            return {"loss": paddle.to_tensor(0.0)}

        T_in = branch_logits_list[0].shape[1]
        vocab_size = branch_logits_list[0].shape[2]

        for n, logits in enumerate(branch_logits_list):
            stride = n + 1  # Branch n predicts token at position i + stride
            for i in range(T_in):
                target_idx = i + stride
                if target_idx >= label_gtc.shape[1]:
                    break

                # Valid mask: position i <= sample length and target position <= sample length + 1 (including EOS)
                valid_mask = (target_idx <= (lengths + 1)) & (i <= lengths)

                if not valid_mask.any():
                    continue

                targets = paddle.where(
                    valid_mask,
                    label_gtc[:, target_idx],
                    paddle.zeros_like(label_gtc[:, target_idx])
                )
                targets = paddle.clip(targets, min=0, max=vocab_size - 1)

                logits_step = logits[:, i, :]  # [B, vocab_size]

                if self.smoothing:
                    one_hot = F.one_hot(targets, vocab_size)
                    one_hot = one_hot * (1.0 - self.eps) + (1.0 - one_hot) * self.eps / (vocab_size - 1)
                    log_prob = F.log_softmax(logits_step, axis=-1)
                    loss_sample = -(one_hot * log_prob).sum(axis=-1)
                else:
                    loss_sample = F.cross_entropy(logits_step, targets, reduction="none")

                masked_loss = loss_sample * valid_mask.astype("float32")
                total_loss += masked_loss.sum()
                total_valid += valid_mask.astype("float32").sum()

        mean_loss = total_loss / paddle.maximum(total_valid, paddle.to_tensor(1.0))
        return {"loss": mean_loss}


class FlexARLoss(nn.Layer):
    """Ground-truth AR loss plus optional CTC-teacher soft supervision."""

    def __init__(self, eps: float = 0.1, smoothing: bool = True,
                 teacher_loss_weight: float = 0.0, **kwargs):
        super().__init__()
        self.eps = float(eps)
        self.smoothing = bool(smoothing)
        self.teacher_loss_weight = float(teacher_loss_weight)

    @staticmethod
    def _read_targets(batch):
        label = None
        lengths = None
        teacher_soft_targets = None
        teacher_weights = None
        if isinstance(batch, dict):
            label = batch.get("label_gtc", batch.get("label"))
            lengths = batch.get("length")
            teacher_soft_targets = batch.get("teacher_soft_targets")
            teacher_weights = batch.get("teacher_weights")
        elif isinstance(batch, (list, tuple)):
            labels = []
            for item in batch:
                if not hasattr(item, "ndim"):
                    continue
                if (item.ndim == 2
                        and item.dtype in (paddle.int64, paddle.int32)):
                    labels.append(item)
                elif (item.ndim == 1
                        and item.dtype in (paddle.int64, paddle.int32)):
                    lengths = item
                elif item.ndim == 3 and "float" in str(item.dtype).lower():
                    teacher_soft_targets = item
                elif item.ndim == 2 and "float" in str(item.dtype).lower():
                    teacher_weights = item
            if labels:
                label = labels[-1]
        return label, lengths, teacher_soft_targets, teacher_weights

    def forward(self, predicts, batch):
        if isinstance(predicts, dict):
            logits = predicts.get("ar_logits")
        else:
            logits = predicts
        if logits is None:
            raise ValueError("FlexARLoss expects predictions['ar_logits']")

        label, lengths, teacher_soft_targets, teacher_weights = self._read_targets(batch)
        if label is None:
            raise ValueError("FlexARLoss requires NRTR label targets")
        if lengths is None:
            eos = (label == 3).astype("int64")
            eos_position = paddle.argmax(eos, axis=1)
            lengths = paddle.maximum(eos_position - 1, paddle.zeros_like(eos_position))
        lengths = paddle.cast(lengths, "int64")

        batch_size, time_steps, vocab_size = logits.shape
        targets = label[:, 1:time_steps + 1]
        if targets.shape[1] != time_steps:
            raise ValueError(
                "Shifted label length {} does not match decoder output {}".format(
                    targets.shape[1], time_steps))

        # For N characters, positions 0..N-1 predict characters and position N
        # predicts EOS. Padding after EOS is excluded from the primary objective.
        positions = paddle.arange(time_steps, dtype="int64").reshape([1, -1])
        valid_mask = positions <= lengths.reshape([-1, 1])
        targets = paddle.clip(
            paddle.cast(targets, "int64"), min=0, max=vocab_size - 1)
        flat_logits = logits.reshape([-1, vocab_size])
        flat_targets = targets.reshape([-1])

        if self.smoothing and self.eps > 0.0 and vocab_size > 1:
            one_hot = F.one_hot(flat_targets, vocab_size).astype(logits.dtype)
            one_hot = (one_hot * (1.0 - self.eps)
                       + (1.0 - one_hot) * self.eps / (vocab_size - 1))
            flat_loss = -(one_hot * F.log_softmax(flat_logits, axis=-1)).sum(axis=-1)
        else:
            flat_loss = F.cross_entropy(
                flat_logits, flat_targets, reduction="none")

        gt_loss_map = flat_loss.reshape([batch_size, time_steps])
        gt_mask = valid_mask.astype(gt_loss_map.dtype)
        gt_count = paddle.maximum(
            gt_mask.sum(), paddle.ones([], dtype=gt_loss_map.dtype))
        gt_loss = (gt_loss_map * gt_mask).sum() / gt_count

        teacher_loss = paddle.zeros([], dtype=logits.dtype)
        if self.teacher_loss_weight > 0.0:
            if teacher_soft_targets is None or teacher_weights is None:
                raise ValueError(
                    "teacher_loss_weight > 0 requires teacher_soft_targets "
                    "and teacher_weights in each training batch")
            if (teacher_soft_targets.shape[1] != time_steps
                    or teacher_weights.shape[1] != time_steps):
                raise ValueError(
                    "Teacher target length must match autoregressive logits")
            char_count = teacher_soft_targets.shape[2]
            if char_count + 4 != vocab_size:
                raise ValueError(
                    "Teacher digit/character count {} does not match AR vocab {}".format(
                        char_count, vocab_size))

            q = paddle.cast(teacher_soft_targets, logits.dtype)
            q = q / paddle.maximum(
                q.sum(axis=-1, keepdim=True),
                paddle.full([batch_size, time_steps, 1], 1e-8, dtype=logits.dtype))
            log_p = F.log_softmax(logits[:, :, 4:4 + char_count], axis=-1)
            log_q = paddle.log(paddle.clip(q, min=1e-8))
            kl_per_token = (q * (log_q - log_p)).sum(axis=-1)

            weights = paddle.cast(teacher_weights, logits.dtype)
            # Teacher CTC has no EOS target; only character positions are distilled.
            char_positions = positions < lengths.reshape([-1, 1])
            weights = weights * char_positions.astype(logits.dtype)
            weight_sum = paddle.maximum(
                weights.sum(), paddle.ones([], dtype=logits.dtype))
            teacher_loss = (kl_per_token * weights).sum() / weight_sum

        total_loss = gt_loss + self.teacher_loss_weight * teacher_loss
        return {
            "loss": total_loss,
            "gt_loss": gt_loss,
            "teacher_loss": teacher_loss,
        }
