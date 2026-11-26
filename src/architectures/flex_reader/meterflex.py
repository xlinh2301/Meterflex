"""MeterFlex: FlexReader-style SP + MP decoder for water-meter digit strings.

Adapted from FlexReader (Sub-string Perception + Multi-branch Prediction):

* SP  : 4 NRTR-compatible decoder blocks (post-norm, d=384). Parameter names
        mirror PaddleOCR's NRTR ``gtc_head`` so a pretrained B0 NRTR head loads
        verbatim -> at initialisation the model *is* B0's autoregressive branch.
* MP  : L linear heads on the SP hidden state. Head 1 is B0's ``tgt_word_prj``;
        head n predicts the character n-1 steps ahead.
* Memory: ``before_gtc`` (B0) followed by a zero-initialised PARN residual neck
        that mixes in the PACER high-resolution feature map.
* Decoding stays strictly left-to-right with stride 1. The MP heads are used for
        *consensus*: every character is predicted from up to L different
        (step, head) pairs and the log-probabilities are fused.

No CTC head, CTC loss or CTC decoding exists in this module.
"""

from __future__ import annotations

import math

import numpy as np
import paddle
import paddle.nn as nn
import paddle.nn.functional as F
from architectures.pacer_net_v2 import PARNResidualNeck

from .flex_ar import sinusoid_table
from .flex_guided import FlexGuidedLoss, FlexGuidedModel

NEG_INF = -1.0e4


class SPAttention(nn.Layer):
    """NRTR multi-head attention (same parameter names) that returns weights."""

    def __init__(self, d_model, num_heads, dropout=0.0, self_attn=False):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim ** -0.5
        self.self_attn = self_attn
        if self_attn:
            self.qkv = nn.Linear(d_model, d_model * 3)
        else:
            self.q = nn.Linear(d_model, d_model)
            self.kv = nn.Linear(d_model, d_model * 2)
        self.attn_drop = nn.Dropout(dropout)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, query, key=None, bias=None, need_weights=False):
        batch, q_len = query.shape[0], query.shape[1]
        h, hd = self.num_heads, self.head_dim
        if self.self_attn:
            qkv = self.qkv(query).reshape([batch, q_len, 3, h, hd]).transpose(
                [2, 0, 3, 1, 4])
            q, k, v = qkv[0], qkv[1], qkv[2]
        else:
            k_len = key.shape[1]
            q = self.q(query).reshape([batch, q_len, h, hd]).transpose(
                [0, 2, 1, 3])
            kv = self.kv(key).reshape([batch, k_len, 2, h, hd]).transpose(
                [2, 0, 3, 1, 4])
            k, v = kv[0], kv[1]
        scores = paddle.matmul(q, k, transpose_y=True) * self.scale
        if bias is not None:
            scores = scores + bias
        probs = F.softmax(scores, axis=-1)
        out = paddle.matmul(self.attn_drop(probs), v)
        out = out.transpose([0, 2, 1, 3]).reshape([batch, q_len, h * hd])
        out = self.out_proj(out)
        return (out, probs) if need_weights else out


class SPMlp(nn.Layer):
    def __init__(self, d_model, hidden, dropout):
        super().__init__()
        self.fc1 = nn.Linear(d_model, hidden)
        self.act = nn.ReLU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, d_model)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop2(self.fc2(self.drop1(self.act(self.fc1(x)))))


class SPBlock(nn.Layer):
    """Post-norm block identical in structure to PaddleOCR's NRTR decoder."""

    def __init__(self, d_model, num_heads, ffn_dim, attn_dropout, dropout):
        super().__init__()
        self.self_attn = SPAttention(d_model, num_heads, attn_dropout, True)
        self.norm1 = nn.LayerNorm(d_model, epsilon=1e-5)
        self.dropout1 = nn.Dropout(dropout)
        self.cross_attn = SPAttention(d_model, num_heads, attn_dropout, False)
        self.norm2 = nn.LayerNorm(d_model, epsilon=1e-5)
        self.dropout2 = nn.Dropout(dropout)
        self.mlp = SPMlp(d_model, ffn_dim, dropout)
        self.norm3 = nn.LayerNorm(d_model, epsilon=1e-5)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, tgt, memory, causal, memory_bias, need_weights):
        tgt = self.norm1(tgt + self.dropout1(
            self.self_attn(tgt, bias=causal)))
        if need_weights:
            cross, probs = self.cross_attn(
                tgt, memory, memory_bias, need_weights=True)
        else:
            cross, probs = self.cross_attn(tgt, memory, memory_bias), None
        tgt = self.norm2(tgt + self.dropout2(cross))
        tgt = self.norm3(tgt + self.dropout3(self.mlp(tgt)))
        return tgt, probs


class MeterFlexHead(nn.Layer):
    PAD_ID, UNK_ID, BOS_ID, EOS_ID, FIRST_CHAR_ID = 0, 1, 2, 3, 4

    def __init__(self,
                 in_channels=480,
                 d_model=384,
                 num_heads=12,
                 num_layers=4,
                 ffn_dim=1536,
                 dropout=0.1,
                 attn_dropout=0.0,
                 max_text_length=10,
                 vocab_size=15,
                 num_mp_heads=3,
                 use_parn=True,
                 high_res_channels=128,
                 parn_hidden_dim=64,
                 parn_kernel_size=3,
                 prefix_noise=0.0,
                 use_valid_mask=False,
                 decode_mode="consensus",
                 view_weights=(1.0, 0.5, 0.25),
                 **kwargs):
        super().__init__()
        self.d_model = int(d_model)
        self.vocab_size = int(vocab_size)
        self.max_text_length = int(max_text_length)
        self.max_steps = self.max_text_length - 1
        self.num_mp = int(num_mp_heads)
        self.prefix_noise = float(prefix_noise)
        self.use_valid_mask = bool(use_valid_mask)
        self.decode_mode = decode_mode
        self.view_weights = [float(v) for v in view_weights]
        self.mp_grad_scale = 1.0

        self.before_gtc = nn.Linear(int(in_channels), self.d_model,
                                    bias_attr=False)
        self.use_parn = bool(use_parn)
        if self.use_parn:
            self.parn = PARNResidualNeck(
                sequence_dim=self.d_model,
                high_res_channels=int(high_res_channels),
                hidden_dim=int(parn_hidden_dim),
                kernel_size=int(parn_kernel_size))

        self.embedding = nn.Embedding(self.vocab_size, self.d_model,
                                      padding_idx=0)
        self.register_buffer(
            "text_pos", sinusoid_table(self.max_text_length + 2, self.d_model),
            persistable=False)
        self.embed_drop = nn.Dropout(dropout)
        self.decoder = nn.LayerList([
            SPBlock(self.d_model, int(num_heads), int(ffn_dim),
                    float(attn_dropout), float(dropout))
            for _ in range(int(num_layers))
        ])
        self.mp_heads = nn.LayerList([
            nn.Linear(self.d_model, self.vocab_size, bias_attr=False)
            for _ in range(self.num_mp)
        ])

    # ------------------------------------------------------------ init
    @paddle.no_grad()
    def load_from_b0(self, b0_head):
        """Copy before_gtc, embedding, decoder blocks and tgt_word_prj."""
        gtc = b0_head.gtc_head
        self.before_gtc.weight.set_value(b0_head.before_gtc[1].fc.weight)
        self.embedding.weight.set_value(gtc.embedding.embedding.weight)
        self.decoder.set_state_dict(gtc.decoder.state_dict())
        for head in self.mp_heads:  # heads >=2 start as copies of head 1
            head.weight.set_value(gtc.tgt_word_prj.weight)

    # -------------------------------------------------------------- io
    @staticmethod
    def _is_int(value):
        return hasattr(value, "ndim") and value.dtype in (
            paddle.int32, paddle.int64)

    def _read_targets(self, targets):
        label = lengths = valid_ratio = None
        if isinstance(targets, (list, tuple)):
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

    def _memory(self, features):
        semantic = features["semantic"]
        seq = paddle.mean(semantic, axis=2).transpose([0, 2, 1])  # [B,T,C]
        memory = self.before_gtc(seq)
        if self.use_parn:
            memory = self.parn(memory, features["high_res"])
        return memory

    @staticmethod
    def _memory_bias(valid_ratio, batch, steps, dtype):
        if valid_ratio is None:
            return None
        ratio = paddle.clip(
            paddle.cast(paddle.reshape(valid_ratio, [-1]), "float32"),
            min=1.0 / steps, max=1.0)
        valid = paddle.clip(
            paddle.ceil(ratio * steps).astype("int64"), min=1, max=steps)
        keep = paddle.arange(steps, dtype="int64").reshape([1, -1]) < \
            valid.reshape([-1, 1])
        bias = paddle.where(
            keep, paddle.zeros([batch, steps], dtype=dtype),
            paddle.full([batch, steps], NEG_INF, dtype=dtype))
        return bias.reshape([batch, 1, 1, steps])

    # ------------------------------------------------------------ core
    def _run_decoder(self, prefix, memory, memory_bias, need_weights):
        steps = prefix.shape[1]
        x = self.embedding(prefix) * math.sqrt(self.d_model)
        x = self.embed_drop(
            x + self.text_pos[:steps].unsqueeze(0).astype(x.dtype))
        causal = paddle.triu(
            paddle.full([steps, steps], NEG_INF, dtype=x.dtype), diagonal=1
        ).reshape([1, 1, steps, steps])
        attn_list = []
        for block in self.decoder:
            x, probs = block(x, memory, causal, memory_bias, need_weights)
            if probs is not None:
                attn_list.append(paddle.mean(probs, axis=1))
        return x, attn_list

    @paddle.no_grad()
    def _decode(self, memory, memory_bias):
        batch = memory.shape[0]
        views_n = self.num_mp if self.decode_mode == "consensus" else 1
        w = self.view_weights
        block = np.zeros([self.vocab_size], dtype="float32")
        block[[self.PAD_ID, self.UNK_ID, self.BOS_ID]] = NEG_INF
        if self.vocab_size > 14:  # NRTR adds one unused class (out_channels+1)
            block[14:] = NEG_INF
        block = paddle.to_tensor(block)

        tokens = paddle.full([batch, 1], self.BOS_ID, dtype="int64")
        conf = paddle.ones([batch, 1], dtype="float32")
        agree = paddle.ones([batch, 1], dtype="float32")
        finished = paddle.zeros([batch], dtype="bool")
        history = []
        for s in range(self.max_steps):
            hidden, _ = self._run_decoder(tokens, memory, memory_bias, False)
            h_last = hidden[:, -1, :]
            lps = [F.log_softmax(
                paddle.cast(self.mp_heads[n](h_last), "float32") + block,
                axis=-1) for n in range(self.num_mp)]
            history.append(lps)
            views = [lps[0]]
            comb, wsum = w[0] * lps[0], w[0]
            for n in range(1, views_n):
                if s - n >= 0:
                    prev = history[s - n][n]
                    views.append(prev)
                    comb = comb + w[n] * prev
                    wsum += w[n]
            probs = F.softmax(comb / wsum, axis=-1)
            token = paddle.argmax(probs, axis=-1).astype("int64")
            score = paddle.max(probs, axis=-1)
            votes = sum(
                (paddle.argmax(v, axis=-1) == token).astype("float32")
                for v in views) / float(len(views))
            token = paddle.where(finished, paddle.zeros_like(token), token)
            score = paddle.where(finished, paddle.zeros_like(score), score)
            tokens = paddle.concat([tokens, token.unsqueeze(1)], axis=1)
            conf = paddle.concat([conf, score.unsqueeze(1)], axis=1)
            agree = paddle.concat([agree, votes.unsqueeze(1)], axis=1)
            finished = paddle.logical_or(finished, token == self.EOS_ID)
            if bool(paddle.all(finished).item()):
                break
        return {"token_ids": tokens, "token_confidence": conf,
                "view_agreement": agree}

    def forward(self, features, targets=None):
        label, _length, valid_ratio = self._read_targets(targets)
        if not self.use_valid_mask:  # B0's NRTR attends to padded frames too
            valid_ratio = None
        memory = self._memory(features)
        batch, steps = memory.shape[0], memory.shape[1]
        memory_bias = self._memory_bias(valid_ratio, batch, steps, memory.dtype)
        if not self.training:
            return self._decode(memory, memory_bias)
        return self.teacher_forced(memory, memory_bias, label)

    def teacher_forced(self, memory, memory_bias, label):
        if label is None:
            raise ValueError("training requires NRTR labels in targets")
        decoder_in = paddle.cast(label[:, :-1], "int64")
        clean = paddle.ones(decoder_in.shape, dtype="float32")
        if self.prefix_noise > 0.0 and self.training:
            is_char = decoder_in >= self.FIRST_CHAR_ID
            noisy = paddle.logical_and(
                paddle.rand(decoder_in.shape) < self.prefix_noise, is_char)
            random_tok = paddle.randint(
                self.FIRST_CHAR_ID, self.vocab_size, decoder_in.shape)
            decoder_in = paddle.where(noisy, random_tok, decoder_in)
            clean = (~(paddle.cumsum(noisy.astype("int64"), axis=1) > 0)
                     ).astype("float32")
        hidden, attn_list = self._run_decoder(
            decoder_in, memory, memory_bias, True)
        logits1 = self.mp_heads[0](hidden)
        g = float(self.mp_grad_scale)
        hid_n = hidden if g >= 1.0 else hidden * g + hidden.detach() * (1 - g)
        mp_logits = [self.mp_heads[n](hid_n) for n in range(1, self.num_mp)]
        return {"ar_logits": logits1, "mp_logits": mp_logits,
                "hidden": hidden, "cross_attn": attn_list,
                "prefix_clean": clean}


class MeterFlexModel(FlexGuidedModel):
    """PacerLCNetV3 + MeterFlexHead with a frozen B0 teacher (training only)."""

    def __init__(self, config):
        teacher_cfg = dict(config.get("Teacher") or {})
        super().__init__(config)
        self.mp_grad_start = int(teacher_cfg.get("mp_grad_start_step", 0))
        self.mp_grad_end = int(teacher_cfg.get("mp_grad_end_step", 0))
        if self.teacher is not None and teacher_cfg.get("init_head", True):
            self.head.load_from_b0(self.teacher.model.head)

    def _mp_scale(self):
        if self.mp_grad_end <= self.mp_grad_start:
            return 1.0
        frac = (self._step - self.mp_grad_start) / float(
            self.mp_grad_end - self.mp_grad_start)
        return max(0.0, min(1.0, frac))

    def forward(self, x, data=None):
        if self.training:
            self.head.mp_grad_scale = self._mp_scale()
        return super().forward(x, data)


class MeterFlexLoss(FlexGuidedLoss):
    """One-to-many CE over MP heads + NRTR KD + sub-string attention guide."""

    def __init__(self, mp_loss_weights=(1.0, 0.5, 0.5), attn_substring=1,
                 **kwargs):
        super().__init__(**kwargs)
        self.mp_w = [float(v) for v in mp_loss_weights]
        self.substring = int(attn_substring)

    def _head_ce(self, logits, label, length, n):
        batch, steps, vocab = logits.shape
        width = label.shape[1]
        padded = paddle.concat(
            [label, paddle.zeros([batch, n], dtype=label.dtype)], axis=1)
        target = paddle.clip(padded[:, n:n + steps], min=0, max=vocab - 1)
        pos = paddle.arange(steps, dtype="int64").reshape([1, -1])
        valid = pos <= (length.reshape([-1, 1]) - n + 1)
        flat = logits.reshape([-1, vocab])
        flat_t = target.reshape([-1])
        log_p = F.log_softmax(flat, axis=-1)
        if self.eps > 0:
            oh = F.one_hot(flat_t, vocab).astype(flat.dtype)
            sm = oh * (1 - self.eps) + (1 - oh) * self.eps / (vocab - 1)
            ce = -(sm * log_p).sum(-1)
        else:
            ce = -paddle.take_along_axis(
                log_p, flat_t.unsqueeze(-1), axis=-1).squeeze(-1)
        return self._masked_mean(ce.reshape([batch, steps]), valid), valid

    def forward(self, predicts, batch):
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
        scale = self.guide_scale()
        teacher = predicts.get("teacher")
        if teacher:
            kd_mask = valid1 if clean is None else paddle.logical_and(
                valid1, paddle.cast(clean, "bool"))
            t_logits = teacher["nrtr_logits"]
            used = min(steps, t_logits.shape[1])
            common = min(logits1.shape[2], t_logits.shape[2])
            if self.lambda_kd > 0:
                s = logits1[:, :used, :common] / self.tau
                q = F.softmax(t_logits[:, :used, :common] / self.tau, axis=-1)
                kl = (q * (paddle.log(paddle.clip(q, min=1e-8)) -
                           F.log_softmax(s, axis=-1))).sum(-1)
                kd_loss = self._masked_mean(kl, kd_mask[:, :used]) * (
                    self.tau ** 2)
            if self.lambda_hint > 0:
                dim = teacher["nrtr_hidden"].shape[-1]
                h_s = F.layer_norm(predicts["hidden"][:, :used], [dim])
                h_t = F.layer_norm(teacher["nrtr_hidden"][:, :used], [dim])
                hint_loss = self._masked_mean(
                    ((h_s - h_t) ** 2).mean(-1), kd_mask[:, :used])
            if self.lambda_attn > 0 and predicts.get("cross_attn"):
                target_a = teacher["attn_target"]  # [B,N,T], rows = chars
                chars = target_a.shape[1]
                lw = self.substring
                if lw > 1:
                    pad = paddle.zeros(
                        [target_a.shape[0], lw - 1, target_a.shape[2]],
                        dtype=target_a.dtype)
                    padded = paddle.concat([target_a, pad], axis=1)
                    union = sum(padded[:, k:k + chars, :] for k in range(lw))
                    target_a = union / paddle.clip(
                        union.sum(-1, keepdim=True), min=1e-8)
                weight = teacher["attn_weight"][:, :chars]
                char_mask = paddle.logical_and(
                    pos[:, :chars] < length.reshape([-1, 1]), weight > 0.5)
                losses = []
                for idx in self.attn_layers:
                    attn = predicts["cross_attn"][idx][:, :chars, :]
                    kl_a = (target_a * (
                        paddle.log(paddle.clip(target_a, min=1e-8)) -
                        paddle.log(paddle.clip(attn, min=1e-8)))).sum(-1)
                    losses.append(self._masked_mean(kl_a, char_mask))
                attn_loss = sum(losses) / len(losses)

        total = gt_total + scale * (self.lambda_kd * kd_loss +
                                    self.lambda_attn * attn_loss +
                                    self.lambda_hint * hint_loss)
        self._step += 1
        out = {"loss": total, "gt_loss": gt1, "kd_loss": kd_loss,
               "attn_loss": attn_loss, "hint_loss": hint_loss,
               "guide_scale": paddle.full([], scale, dtype=logits1.dtype)}
        for n, ce in enumerate(mp_terms, start=2):
            out["mp%d_loss" % n] = ce
        return out
