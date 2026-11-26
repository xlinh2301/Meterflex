"""SP-MP Autoregressive Decoder for MeterFlex.

* SP  : 4 post-norm Transformer decoder blocks (d=384, 12 heads), matching the
        pretrained PP-OCRv4 NRTR decoder structure for warm-start loading.
* MP  : L linear heads on the SP hidden state. Head 1 predicts the next token;
        look-ahead heads n >= 2 predict n-1 positions ahead.
* Consensus: Inference remains strictly left-to-right at stride 1; predictions
        from up to L (step, head) pairs are fused via weighted log-prob voting.
"""

from __future__ import annotations

import math

import numpy as np
import paddle
import paddle.nn as nn
import paddle.nn.functional as F

from meterflex.neck import PARNResidualNeck

NEG_INF = -1.0e4


def sinusoid_positional_encoding(length: int, dim: int) -> paddle.Tensor:
    """Create sinusoidal positional encoding table [length, dim]."""
    position = np.arange(length, dtype=np.float32)[:, None]
    div = np.exp(-math.log(10000.0) * np.arange(0, dim, 2, dtype=np.float32) / dim)
    table = np.zeros((length, dim), dtype=np.float32)
    table[:, 0::2] = np.sin(position * div)
    table[:, 1::2] = np.cos(position * div)
    return paddle.to_tensor(table)


class SPAttention(nn.Layer):
    """Multi-head attention block (self- or cross-attention) with optional weight return."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0, self_attn: bool = False):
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

    def forward(self, query, key=None, bias=None, need_weights: bool = False):
        batch, q_len = query.shape[0], query.shape[1]
        h, hd = self.num_heads, self.head_dim
        if self.self_attn:
            qkv = self.qkv(query).reshape([batch, q_len, 3, h, hd]).transpose([2, 0, 3, 1, 4])
            q, k, v = qkv[0], qkv[1], qkv[2]
        else:
            k_len = key.shape[1]
            q = self.q(query).reshape([batch, q_len, h, hd]).transpose([0, 2, 1, 3])
            kv = self.kv(key).reshape([batch, k_len, 2, h, hd]).transpose([2, 0, 3, 1, 4])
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
    """Feed-forward MLP inside each SPBlock."""

    def __init__(self, d_model: int, hidden: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(d_model, hidden)
        self.act = nn.ReLU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, d_model)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: paddle.Tensor) -> paddle.Tensor:
        return self.drop2(self.fc2(self.drop1(self.act(self.fc1(x)))))


class SPBlock(nn.Layer):
    """Post-norm Transformer decoder block."""

    def __init__(self, d_model: int, num_heads: int, ffn_dim: int, attn_dropout: float, dropout: float):
        super().__init__()
        self.self_attn = SPAttention(d_model, num_heads, attn_dropout, self_attn=True)
        self.norm1 = nn.LayerNorm(d_model, epsilon=1e-5)
        self.dropout1 = nn.Dropout(dropout)
        self.cross_attn = SPAttention(d_model, num_heads, attn_dropout, self_attn=False)
        self.norm2 = nn.LayerNorm(d_model, epsilon=1e-5)
        self.dropout2 = nn.Dropout(dropout)
        self.mlp = SPMlp(d_model, ffn_dim, dropout)
        self.norm3 = nn.LayerNorm(d_model, epsilon=1e-5)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, tgt, memory, causal, memory_bias, need_weights: bool):
        tgt = self.norm1(tgt + self.dropout1(self.self_attn(tgt, bias=causal)))
        if need_weights:
            cross, probs = self.cross_attn(tgt, memory, memory_bias, need_weights=True)
        else:
            cross, probs = self.cross_attn(tgt, memory, memory_bias), None
        tgt = self.norm2(tgt + self.dropout2(cross))
        tgt = self.norm3(tgt + self.dropout3(self.mlp(tgt)))
        return tgt, probs


class MeterFlexHead(nn.Layer):
    """PARN sequence refiner + SP Transformer decoder + MP look-ahead consensus heads."""

    PAD_ID, UNK_ID, BOS_ID, EOS_ID, FIRST_CHAR_ID = 0, 1, 2, 3, 4

    def __init__(
        self,
        in_channels: int = 480,
        d_model: int = 384,
        num_heads: int = 12,
        num_layers: int = 4,
        ffn_dim: int = 1536,
        dropout: float = 0.1,
        attn_dropout: float = 0.0,
        max_text_length: int = 10,
        vocab_size: int = 15,
        num_mp_heads: int = 3,
        use_parn: bool = True,
        high_res_channels: int = 128,
        parn_hidden_dim: int = 64,
        parn_kernel_size: int = 3,
        prefix_noise: float = 0.0,
        use_valid_mask: bool = False,
        decode_mode: str = "consensus",
        view_weights=(1.0, 0.5, 0.25),
        **kwargs,
    ) -> None:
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

        self.before_gtc = nn.Linear(int(in_channels), self.d_model, bias_attr=False)
        self.use_parn = bool(use_parn)
        if self.use_parn:
            self.parn = PARNResidualNeck(
                sequence_dim=self.d_model,
                high_res_channels=int(high_res_channels),
                hidden_dim=int(parn_hidden_dim),
                kernel_size=int(parn_kernel_size),
            )

        self.embedding = nn.Embedding(self.vocab_size, self.d_model, padding_idx=0)
        self.register_buffer(
            "text_pos",
            sinusoid_positional_encoding(self.max_text_length + 2, self.d_model),
            persistable=False,
        )
        self.embed_drop = nn.Dropout(dropout)
        self.decoder = nn.LayerList([
            SPBlock(self.d_model, int(num_heads), int(ffn_dim), float(attn_dropout), float(dropout))
            for _ in range(int(num_layers))
        ])
        self.mp_heads = nn.LayerList([
            nn.Linear(self.d_model, self.vocab_size, bias_attr=False)
            for _ in range(self.num_mp)
        ])

    @paddle.no_grad()
    def init_from_teacher_head(self, teacher_head) -> None:
        """Warm-start projection, embedding, decoder blocks, and MP heads from PP-OCRv4 NRTR."""
        gtc = teacher_head.gtc_head
        self.before_gtc.weight.set_value(teacher_head.before_gtc[1].fc.weight)
        self.embedding.weight.set_value(gtc.embedding.embedding.weight)
        self.decoder.set_state_dict(gtc.decoder.state_dict())
        for head in self.mp_heads:
            head.weight.set_value(gtc.tgt_word_prj.weight)

    @staticmethod
    def _is_int(value) -> bool:
        return hasattr(value, "ndim") and value.dtype in (paddle.int32, paddle.int64)

    def extract_targets(self, targets):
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

    def build_memory(self, features: dict) -> paddle.Tensor:
        semantic = features["semantic"]
        seq = paddle.mean(semantic, axis=2).transpose([0, 2, 1])  # [B, T, C]
        memory = self.before_gtc(seq)
        if self.use_parn:
            memory = self.parn(memory, features["high_res"])
        return memory

    @staticmethod
    def build_memory_bias(valid_ratio, batch: int, steps: int, dtype):
        if valid_ratio is None:
            return None
        ratio = paddle.clip(paddle.cast(paddle.reshape(valid_ratio, [-1]), "float32"), min=1.0 / steps, max=1.0)
        valid = paddle.clip(paddle.ceil(ratio * steps).astype("int64"), min=1, max=steps)
        keep = paddle.arange(steps, dtype="int64").reshape([1, -1]) < valid.reshape([-1, 1])
        bias = paddle.where(
            keep,
            paddle.zeros([batch, steps], dtype=dtype),
            paddle.full([batch, steps], NEG_INF, dtype=dtype),
        )
        return bias.reshape([batch, 1, 1, steps])

    def run_sp_decoder(self, prefix, memory, memory_bias, need_weights: bool):
        steps = prefix.shape[1]
        x = self.embedding(prefix) * math.sqrt(self.d_model)
        x = self.embed_drop(x + self.text_pos[:steps].unsqueeze(0).astype(x.dtype))
        causal = paddle.triu(
            paddle.full([steps, steps], NEG_INF, dtype=x.dtype),
            diagonal=1,
        ).reshape([1, 1, steps, steps])
        attn_list = []
        for block in self.decoder:
            x, probs = block(x, memory, causal, memory_bias, need_weights)
            if probs is not None:
                attn_list.append(paddle.mean(probs, axis=1))
        return x, attn_list

    @paddle.no_grad()
    def consensus_decode(self, memory: paddle.Tensor, memory_bias) -> dict:
        """Left-to-right stride-1 decoding with multi-head weighted log-prob consensus."""
        batch = memory.shape[0]
        views_n = self.num_mp if self.decode_mode == "consensus" else 1
        w = self.view_weights
        block = np.zeros([self.vocab_size], dtype="float32")
        block[[self.PAD_ID, self.UNK_ID, self.BOS_ID]] = NEG_INF
        if self.vocab_size > 14:
            block[14:] = NEG_INF
        block = paddle.to_tensor(block)

        tokens = paddle.full([batch, 1], self.BOS_ID, dtype="int64")
        conf = paddle.ones([batch, 1], dtype="float32")
        agree = paddle.ones([batch, 1], dtype="float32")
        finished = paddle.zeros([batch], dtype="bool")
        history = []
        for s in range(self.max_steps):
            hidden, _ = self.run_sp_decoder(tokens, memory, memory_bias, False)
            h_last = hidden[:, -1, :]
            lps = [
                F.log_softmax(paddle.cast(self.mp_heads[n](h_last), "float32") + block, axis=-1)
                for n in range(self.num_mp)
            ]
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
            votes = sum((paddle.argmax(v, axis=-1) == token).astype("float32") for v in views) / float(len(views))
            token = paddle.where(finished, paddle.zeros_like(token), token)
            score = paddle.where(finished, paddle.zeros_like(score), score)
            tokens = paddle.concat([tokens, token.unsqueeze(1)], axis=1)
            conf = paddle.concat([conf, score.unsqueeze(1)], axis=1)
            agree = paddle.concat([agree, votes.unsqueeze(1)], axis=1)
            finished = paddle.logical_or(finished, token == self.EOS_ID)
            if bool(paddle.all(finished).item()):
                break
        return {"token_ids": tokens, "token_confidence": conf, "view_agreement": agree}

    def teacher_forced_forward(self, memory: paddle.Tensor, memory_bias, label: paddle.Tensor) -> dict:
        if label is None:
            raise ValueError("training requires NRTR labels in targets")
        decoder_in = paddle.cast(label[:, :-1], "int64")
        clean = paddle.ones(decoder_in.shape, dtype="float32")
        if self.prefix_noise > 0.0 and self.training:
            is_char = decoder_in >= self.FIRST_CHAR_ID
            noisy = paddle.logical_and(paddle.rand(decoder_in.shape) < self.prefix_noise, is_char)
            random_tok = paddle.randint(self.FIRST_CHAR_ID, self.vocab_size, decoder_in.shape)
            decoder_in = paddle.where(noisy, random_tok, decoder_in)
            clean = (~(paddle.cumsum(noisy.astype("int64"), axis=1) > 0)).astype("float32")
        hidden, attn_list = self.run_sp_decoder(decoder_in, memory, memory_bias, True)
        logits1 = self.mp_heads[0](hidden)
        g = float(self.mp_grad_scale)
        hid_n = hidden if g >= 1.0 else hidden * g + hidden.detach() * (1 - g)
        mp_logits = [self.mp_heads[n](hid_n) for n in range(1, self.num_mp)]
        return {
            "ar_logits": logits1,
            "mp_logits": mp_logits,
            "hidden": hidden,
            "cross_attn": attn_list,
            "prefix_clean": clean,
        }

    def forward(self, features: dict, targets=None) -> dict:
        label, _length, valid_ratio = self.extract_targets(targets)
        if not self.use_valid_mask:
            valid_ratio = None
        memory = self.build_memory(features)
        batch, steps = memory.shape[0], memory.shape[1]
        memory_bias = self.build_memory_bias(valid_ratio, batch, steps, memory.dtype)
        if not self.training:
            return self.consensus_decode(memory, memory_bias)
        return self.teacher_forced_forward(memory, memory_bias, label)
