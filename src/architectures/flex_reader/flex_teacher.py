"""Frozen B0 teacher (CTC + NRTR) used only to *guide* FlexReader training.

The teacher is never part of the student's module tree, state dict, optimizer or
checkpoint, and it is absent at inference. It supplies three guidance signals
computed on the exact (augmented) image the student sees:

* CTC forced-alignment posteriors  -> where each character is located,
* NRTR logits under the ground-truth prefix -> per-position character beliefs,
* NRTR final hidden states -> intermediate "hint" features.
"""

from __future__ import annotations

import numpy as np
import paddle

NEG = -1.0e30


def _lse2(a, b):
    return np.maximum(np.logaddexp(a, b), NEG)


def batched_ctc_char_posteriors(probs, labels, lengths, valid_steps, blank=0):
    """CTC forward-backward character posteriors for a whole batch.

    Args:
        probs: float array [B, T, C] of CTC softmax probabilities.
        labels: int array [B, N] of CTC class ids (1..C-1), zero padded.
        lengths: int array [B] of true label lengths (1 <= len <= N).
        valid_steps: int array [B] of unpadded frame counts.

    Returns:
        gamma: float32 [B, N, T] posterior mass of each character per frame
            (zeros for padded characters/frames), and ok: bool [B] marking
            samples that admit at least one valid CTC path.
    """
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    lengths = np.asarray(lengths, dtype=np.int64)
    valid_steps = np.asarray(valid_steps, dtype=np.int64)
    batch, steps, classes = probs.shape
    max_chars = labels.shape[1]
    states = 2 * max_chars + 1

    logp = np.log(np.clip(probs, 1e-12, 1.0))
    ext = np.full((batch, states), blank, dtype=np.int64)
    ext[:, 1::2] = labels
    ext = np.clip(ext, 0, classes - 1)
    emit = np.take_along_axis(
        logp, np.repeat(ext[:, None, :], steps, axis=1), axis=2)

    frame_pad = np.arange(steps)[None, :] >= valid_steps[:, None]
    pad_emit = np.where(ext[:, None, :] == blank, 0.0, NEG)
    emit = np.where(frame_pad[:, :, None], pad_emit, emit)
    state_len = 2 * lengths + 1
    state_ok = np.arange(states)[None, :] < state_len[:, None]
    emit = np.where(state_ok[:, None, :], emit, NEG)

    skip = np.zeros((batch, states), dtype=bool)
    skip[:, 2:] = (ext[:, 2:] != blank) & (ext[:, 2:] != ext[:, :-2])

    alpha = np.full((batch, steps, states), NEG)
    alpha[:, 0, 0] = emit[:, 0, 0]
    alpha[:, 0, 1] = emit[:, 0, 1]
    for t in range(1, steps):
        prev = alpha[:, t - 1]
        shift1 = np.concatenate([np.full((batch, 1), NEG), prev[:, :-1]], 1)
        shift2 = np.concatenate([np.full((batch, 2), NEG), prev[:, :-2]], 1)
        shift2 = np.where(skip, shift2, NEG)
        alpha[:, t] = np.maximum(
            _lse2(_lse2(prev, shift1), shift2) + emit[:, t], NEG)

    beta = np.full((batch, steps, states), NEG)
    rows = np.arange(batch)
    beta[rows, steps - 1, state_len - 1] = 0.0
    beta[rows, steps - 1, state_len - 2] = 0.0
    allow2 = np.zeros((batch, states), dtype=bool)
    allow2[:, :-2] = skip[:, 2:]
    for t in range(steps - 2, -1, -1):
        nxt = emit[:, t + 1] + beta[:, t + 1]
        nxt = np.maximum(nxt, NEG)
        shift1 = np.concatenate([nxt[:, 1:], np.full((batch, 1), NEG)], 1)
        shift2 = np.concatenate([nxt[:, 2:], np.full((batch, 2), NEG)], 1)
        shift2 = np.where(allow2, shift2, NEG)
        beta[:, t] = np.maximum(_lse2(_lse2(nxt, shift1), shift2), NEG)

    last = alpha[:, steps - 1]
    log_z = _lse2(last[rows, state_len - 1], last[rows, state_len - 2])
    ok = log_z > -1.0e20
    log_gamma = alpha + beta - np.where(ok, log_z, 0.0)[:, None, None]
    gamma = np.exp(np.minimum(log_gamma, 0.0))
    gamma = gamma[:, :, 1::2].transpose(0, 2, 1)  # [B, N, T]
    char_ok = np.arange(max_chars)[None, :] < lengths[:, None]
    gamma = gamma * char_ok[:, :, None] * (~frame_pad)[:, None, :]
    gamma = gamma * ok[:, None, None]
    return gamma.astype(np.float32), ok


def smooth_and_normalize(gamma, sigma):
    """Optionally blur [B,N,T] posteriors along time, then normalise per char."""
    if sigma and sigma > 0:
        radius = max(1, int(round(3 * sigma)))
        grid = np.arange(-radius, radius + 1, dtype=np.float32)
        kernel = np.exp(-0.5 * (grid / sigma) ** 2)
        kernel /= kernel.sum()
        padded = np.pad(gamma, ((0, 0), (0, 0), (radius, radius)))
        out = np.zeros_like(gamma)
        for offset, weight in enumerate(kernel):
            out += weight * padded[:, :, offset:offset + gamma.shape[2]]
        gamma = out
    total = gamma.sum(axis=-1, keepdims=True)
    return gamma / np.maximum(total, 1e-8)


class FrozenB0Teacher:
    """Wraps a PaddleOCR MultiHead (CTC+NRTR) recognizer as a frozen teacher."""

    def __init__(self, architecture, checkpoint, ctc_classes=11,
                 nrtr_classes=14):
        from ppocr.modeling.architectures import build_model

        arch = {k: v for k, v in dict(architecture).items()}
        arch = _deep_copy(arch)
        arch["Head"]["out_channels_list"] = {
            "CTCLabelDecode": int(ctc_classes),
            "NRTRLabelDecode": int(nrtr_classes),
        }
        self.model = build_model(arch)
        state = paddle.load(checkpoint)
        missing, unexpected = [], []
        own = self.model.state_dict()
        filtered = {}
        for key, value in state.items():
            if key in own and tuple(own[key].shape) == tuple(value.shape):
                # AMP-O2 checkpoints store float16 weights; model is float32.
                array = value.numpy() if hasattr(value, "numpy") else value
                filtered[key] = paddle.to_tensor(
                    np.asarray(array), dtype=own[key].dtype)
            else:
                unexpected.append(key)
        missing = [k for k in own if k not in filtered]
        self.model.set_state_dict(filtered)
        self.load_report = {"missing": missing, "unexpected": unexpected}
        self.model.eval()
        for param in self.model.parameters():
            param.stop_gradient = True

        head = self.model.head
        self._captured = []
        head.gtc_head.tgt_word_prj.register_forward_post_hook(
            lambda layer, inputs, output: self._captured.append(inputs[0]))

    def to(self, device=None):
        return self

    @paddle.no_grad()
    def features(self, images):
        return self.model.backbone(images)

    @paddle.no_grad()
    def ctc_probabilities(self, feat):
        head = self.model.head
        probs = head.ctc_head(head.ctc_encoder(feat), None)
        return probs

    @paddle.no_grad()
    def nrtr_teacher_forced(self, feat, label_gtc, max_len):
        head = self.model.head
        src = head.before_gtc(feat)
        tgt = label_gtc[:, :2 + int(max_len)]
        self._captured.clear()
        logits = head.gtc_head.forward_train(src, tgt)
        hidden = self._captured[-1]
        self._captured.clear()
        return logits, hidden

    @paddle.no_grad()
    def nrtr_greedy(self, feat):
        head = self.model.head
        return head.gtc_head.forward_test(head.before_gtc(feat))

    @paddle.no_grad()
    def guidance(self, images, label_ctc, label_gtc, length, valid_ratio,
                 attn_sigma=1.0):
        """Return guidance tensors for one training batch (fp32, no AMP)."""
        with paddle.amp.auto_cast(enable=False):
            images = paddle.cast(images, "float32")
            feat = self.features(images)
            probs = self.ctc_probabilities(feat)
            steps = probs.shape[1]
            max_len = int(paddle.max(paddle.cast(length, "int64")).item())
            logits, hidden = self.nrtr_teacher_forced(feat, label_gtc, max_len)

            lengths = paddle.cast(length, "int64").numpy().reshape(-1)
            labels_np = paddle.cast(label_gtc, "int64").numpy()
            # NRTR ids: 0 pad,1 unk,2 bos,3 eos,4.. digits.  CTC id = digit+1
            # = nrtr_id - 3.
            chars = labels_np[:, 1:1 + max(max_len, 1)] - 3
            chars = np.clip(chars, 0, None)
            valid = np.ceil(
                paddle.cast(valid_ratio, "float32").numpy().reshape(-1) *
                steps).astype(np.int64)
            valid = np.clip(valid, 1, steps)
            gamma, ok = batched_ctc_char_posteriors(
                probs.numpy(), chars, lengths, valid)
            target = smooth_and_normalize(gamma, attn_sigma)
            weight = (target.sum(axis=-1) > 0.5).astype("float32")  # [B,N]
            frame_valid = (np.arange(steps)[None, :] < valid[:, None])
        return {
            "nrtr_logits": paddle.cast(logits, "float32"),
            "nrtr_hidden": paddle.cast(hidden, "float32"),
            "attn_target": paddle.to_tensor(target, dtype="float32"),
            "attn_weight": paddle.to_tensor(weight, dtype="float32"),
            "frame_valid": paddle.to_tensor(frame_valid),
            "ctc_probs": probs,
            "alignment_ok": paddle.to_tensor(ok),
        }


def _deep_copy(value):
    import copy
    return copy.deepcopy(value)
