"""CTC-free left-to-right autoregressive recognition head (FlexReader-G).

Differences from a plain NRTR decoder:

* cross-attention weights are exposed so that CTC forced alignment can guide
  *where* each step looks (guided attention),
* a hint projection exposes decoder hidden states for NRTR feature distillation,
* optional prefix corruption during teacher forcing reduces exposure bias,
* padded frames (``valid_ratio``) are masked out of cross-attention.

No CTC projection, CTC logits or CTC decoding exist in this head.
"""

from __future__ import annotations

import math

import numpy as np
import paddle
import paddle.nn as nn
import paddle.nn.functional as F

NEG_INF = -1.0e4


def sinusoid_table(length, dim):
    position = np.arange(length, dtype=np.float32)[:, None]
    div = np.exp(
        -math.log(10000.0) * np.arange(0, dim, 2, dtype=np.float32) / dim)
    table = np.zeros((length, dim), dtype=np.float32)
    table[:, 0::2] = np.sin(position * div)
    table[:, 1::2] = np.cos(position * div)
    return paddle.to_tensor(table)


class GuidedMHA(nn.Layer):
    """Multi-head attention that can return its attention probabilities."""

    def __init__(self, d_model, nhead, dropout=0.0):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.scale = self.head_dim ** -0.5
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def _split(self, x):
        batch, steps, _ = x.shape
        return x.reshape([batch, steps, self.nhead, self.head_dim]).transpose(
            [0, 2, 1, 3])

    def forward(self, query, memory, bias=None, need_weights=False):
        q = self._split(self.q(query))
        k = self._split(self.k(memory))
        v = self._split(self.v(memory))
        scores = paddle.matmul(q, k, transpose_y=True) * self.scale
        if bias is not None:
            scores = scores + bias
        probs = F.softmax(scores, axis=-1)
        context = paddle.matmul(self.drop(probs), v)
        batch, _, steps, _ = context.shape
        context = context.transpose([0, 2, 1, 3]).reshape(
            [batch, steps, self.nhead * self.head_dim])
        out = self.out(context)
        if need_weights:
            return out, probs
        return out


class FlexARDecoderLayer(nn.Layer):
    """Pre-norm layer: causal self-attn, visual cross-attn, feed-forward."""

    def __init__(self, d_model, nhead, dim_feedforward, dropout):
        super().__init__()
        self.self_attn = GuidedMHA(d_model, nhead, dropout)
        self.cross_attn = GuidedMHA(d_model, nhead, dropout)
        self.fc1 = nn.Linear(d_model, dim_feedforward)
        self.fc2 = nn.Linear(dim_feedforward, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, text, memory, causal_bias, visual_bias, need_weights):
        h = self.norm1(text)
        text = text + self.drop(self.self_attn(h, h, causal_bias))
        h = self.norm2(text)
        if need_weights:
            cross, probs = self.cross_attn(h, memory, visual_bias, True)
        else:
            cross, probs = self.cross_attn(h, memory, visual_bias), None
        text = text + self.drop(cross)
        h = self.norm3(text)
        text = text + self.drop(self.fc2(self.drop(F.gelu(self.fc1(h)))))
        return text, probs


class FlexReaderAutoregressiveHead(nn.Layer):
    """Pure autoregressive digit decoder: one token per step, left to right."""

    PAD_ID = 0
    UNK_ID = 1
    BOS_ID = 2
    EOS_ID = 3
    FIRST_CHAR_ID = 4

    def __init__(self,
                 in_channels=480,
                 d_model=256,
                 nhead=8,
                 num_layers=3,
                 dim_feedforward=1024,
                 dropout=0.1,
                 max_text_length=10,
                 max_visual_length=512,
                 vocab_size=14,
                 hint_dim=384,
                 prefix_noise=0.0,
                 **kwargs):
        super().__init__()
        if vocab_size < 5:
            raise ValueError("vocabulary must hold PAD/UNK/BOS/EOS + chars")
        if d_model % 2 != 0:
            raise ValueError("d_model must be even for sinusoidal positions")
        self.in_channels = int(in_channels)
        self.d_model = int(d_model)
        self.vocab_size = int(vocab_size)
        self.max_text_length = int(max_text_length)
        self.max_visual_length = int(max_visual_length)
        self.prefix_noise = float(prefix_noise)
        # NRTR labels are [BOS, c1..cN, EOS, pad...] with width max_text_length,
        # so the decoder sees max_text_length - 1 positions.
        self.max_steps = self.max_text_length - 1

        self.visual_proj = nn.Linear(self.in_channels, self.d_model)
        self.visual_norm = nn.LayerNorm(self.d_model)
        self.char_embed = nn.Embedding(self.vocab_size, self.d_model)
        self.register_buffer(
            "visual_pos",
            sinusoid_table(self.max_visual_length, self.d_model),
            persistable=False)
        self.register_buffer(
            "text_pos",
            sinusoid_table(self.max_text_length + 2, self.d_model),
            persistable=False)
        self.embed_drop = nn.Dropout(dropout)
        self.layers = nn.LayerList([
            FlexARDecoderLayer(self.d_model, nhead, dim_feedforward, dropout)
            for _ in range(int(num_layers))
        ])
        self.final_norm = nn.LayerNorm(self.d_model)
        self.classifier = nn.Linear(self.d_model, self.vocab_size)
        # hint projection into the NRTR teacher hidden space (training only)
        self.hint = nn.Linear(self.d_model, int(hint_dim))

    # ------------------------------------------------------------------ io
    @staticmethod
    def _is_int(value):
        return (hasattr(value, "ndim") and value.dtype in (
            paddle.int32, paddle.int64))

    def _read_targets(self, targets):
        label = lengths = valid_ratio = None
        if isinstance(targets, dict):
            label = targets.get("label", targets.get("label_gtc"))
            lengths = targets.get("length")
            valid_ratio = targets.get("valid_ratio")
        elif isinstance(targets, (list, tuple)):
            for item in targets:
                if not hasattr(item, "ndim"):
                    continue
                if self._is_int(item) and item.ndim == 2:
                    label = item
                elif self._is_int(item) and item.ndim == 1:
                    lengths = item
                elif item.ndim == 1:
                    valid_ratio = item
        return label, lengths, valid_ratio

    def _visual_sequence(self, features):
        if isinstance(features, (list, tuple)):
            features = features[-1]
        if isinstance(features, dict):
            features = features.get("backbone_out", features.get("semantic"))
        if features.ndim == 4:  # [B,C,H,W] -> [B,W,C]
            features = paddle.mean(features, axis=2).transpose([0, 2, 1])
        elif features.ndim == 3 and features.shape[2] != self.in_channels:
            features = features.transpose([0, 2, 1])
        steps = features.shape[1]
        if steps > self.max_visual_length:
            raise ValueError("visual length {} exceeds {}".format(
                steps, self.max_visual_length))
        visual = self.visual_norm(self.visual_proj(features))
        return visual + self.visual_pos[:steps].unsqueeze(0).astype(visual.dtype)

    def _visual_bias(self, valid_ratio, batch, steps, text_steps, dtype):
        if valid_ratio is None:
            return None
        ratio = paddle.clip(
            paddle.cast(paddle.reshape(valid_ratio, [-1]), "float32"),
            min=1.0 / steps, max=1.0)
        valid = paddle.clip(
            paddle.ceil(ratio * steps).astype("int64"), min=1, max=steps)
        pos = paddle.arange(steps, dtype="int64").reshape([1, -1])
        keep = pos < valid.reshape([-1, 1])  # [B,T]
        bias = paddle.where(
            keep,
            paddle.zeros([batch, steps], dtype=dtype),
            paddle.full([batch, steps], NEG_INF, dtype=dtype))
        return bias.reshape([batch, 1, 1, steps])

    # ---------------------------------------------------------------- core
    def _run_decoder(self, prefix, visual, visual_bias, need_weights):
        batch, steps = prefix.shape
        text = self.char_embed(prefix) * math.sqrt(self.d_model)
        text = self.embed_drop(
            text + self.text_pos[:steps].unsqueeze(0).astype(text.dtype))
        causal = paddle.triu(
            paddle.full([steps, steps], NEG_INF, dtype=text.dtype), diagonal=1)
        causal = causal.reshape([1, 1, steps, steps])
        attn_list = []
        for layer in self.layers:
            text, probs = layer(text, visual, causal, visual_bias,
                                need_weights)
            if probs is not None:
                attn_list.append(paddle.mean(probs, axis=1))  # head mean
        hidden = self.final_norm(text)
        return self.classifier(hidden), hidden, attn_list

    @paddle.no_grad()
    def _decode(self, visual, visual_bias):
        batch = visual.shape[0]
        tokens = paddle.full([batch, 1], self.BOS_ID, dtype="int64")
        confidence = paddle.ones([batch, 1], dtype="float32")
        finished = paddle.zeros([batch], dtype="bool")
        for _ in range(self.max_steps):
            logits, _h, _a = self._run_decoder(
                tokens, visual, visual_bias, False)
            logits = paddle.cast(logits[:, -1, :], "float32")
            # PAD / UNK / BOS are context-only symbols, never emitted.
            keep = np.ones([self.vocab_size], dtype="float32")
            keep[[self.PAD_ID, self.UNK_ID, self.BOS_ID]] = 0.0
            logits = logits + paddle.to_tensor((keep - 1.0) * 1e4)
            probs = F.softmax(logits, axis=-1)
            token = paddle.argmax(probs, axis=-1).astype("int64")
            score = paddle.max(probs, axis=-1)
            token = paddle.where(finished, paddle.zeros_like(token), token)
            score = paddle.where(finished, paddle.zeros_like(score), score)
            tokens = paddle.concat([tokens, token.unsqueeze(1)], axis=1)
            confidence = paddle.concat([confidence, score.unsqueeze(1)], 1)
            finished = paddle.logical_or(finished, token == self.EOS_ID)
            if bool(paddle.all(finished).item()):
                break
        return {"token_ids": tokens, "token_confidence": confidence}

    def forward(self, features, targets=None):
        visual = self._visual_sequence(features)
        label, _lengths, valid_ratio = self._read_targets(targets)
        batch, steps = visual.shape[0], visual.shape[1]
        visual_bias = self._visual_bias(
            valid_ratio, batch, steps, 0, visual.dtype)

        if not self.training:
            return self._decode(visual, visual_bias)
        if label is None:
            raise ValueError("training requires NRTR labels in targets")

        decoder_in = paddle.cast(label[:, :-1], "int64")
        clean = paddle.ones(decoder_in.shape, dtype="float32")
        if self.prefix_noise > 0.0:
            is_char = decoder_in >= self.FIRST_CHAR_ID
            noisy = paddle.logical_and(
                paddle.rand(decoder_in.shape) < self.prefix_noise, is_char)
            random_tok = paddle.randint(
                self.FIRST_CHAR_ID, self.vocab_size, decoder_in.shape)
            decoder_in = paddle.where(noisy, random_tok, decoder_in)
            seen_noise = paddle.cumsum(noisy.astype("int64"), axis=1) > 0
            clean = (~seen_noise).astype("float32")

        logits, hidden, attn_list = self._run_decoder(
            decoder_in, visual, visual_bias, True)
        return {
            "ar_logits": logits,
            "hint": self.hint(hidden),
            "cross_attn": attn_list,
            "prefix_clean": clean,
        }
