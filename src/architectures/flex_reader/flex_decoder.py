"""Authentic FlexReader Architecture Reproduction (arXiv:2610.41426).

Paper: 'FlexReader: Towards Adaptive Decoding Paths for Efficient Arbitrary-Length Scene Text Recognition'
Authors: Zhibin Ma, Pengwen Dai, Zhigang Yao, Xugong Qin, Wenqi Ren, Xiaochun Cao (Sun Yat-sen Univ / Shenzhen Key Lab, Oct 2026).

Components:
1. SubStringPerception:
   - Conditioned on decoded context tokens y_{0:t}.
   - Multi-Head Causal Self-Attention (MHSA) over text sequence with causal mask.
   - Multi-Head Cross-Attention (MHCA) over visual features F_v.
   - Position-wise Feed-Forward Network (MLP).
   - Encodes future sub-string block into hidden state h_t.
2. MultiBranchPrediction:
   - L parallel linear heads projecting hidden state h_t to character vocabulary.
   - Branch n (n in [1, L]) predicts y_{t+n}.
3. AdaptivePrefixDecoding (Algorithm 2):
   - Dynamically selects stride l_t in [1, L] based on confidence threshold tau.
   - Handles arbitrary text lengths L_max <= 25 with automatic <EOS> termination.
"""

from __future__ import annotations

import math
import paddle
import paddle.nn as nn
import paddle.nn.functional as F
from paddle.nn.initializer import XavierNormal, Constant


class SubStringPerception(nn.Layer):
    """Sub-string Perception (SP) Module.
    
    Perceives a sub-string block of future characters from visual features F_v
    conditioned on previously decoded text context.
    """

    def __init__(
        self,
        d_model: int = 120,
        nhead: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        max_len: int = 25,
    ):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.max_len = max_len

        # Positional embedding for decoded sequence
        self.pos_emb = self.create_parameter(
            shape=[1, max_len, d_model],
            default_initializer=XavierNormal(),
        )

        # Causal Self-Attention
        self.self_attn = nn.MultiHeadAttention(d_model, nhead, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # Cross-Attention over visual feature map
        self.cross_attn = nn.MultiHeadAttention(d_model, nhead, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)

        # Feed-forward network
        self.mlp = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )
        self.norm3 = nn.LayerNorm(d_model)

    def forward(
        self,
        text_emb: paddle.Tensor,
        visual_feat: paddle.Tensor,
        attn_mask: paddle.Tensor | None = None,
    ) -> paddle.Tensor:
        """
        Args:
            text_emb: [B, T_dec, d_model]
            visual_feat: [B, W_vis, d_model]
            attn_mask: [T_dec, T_dec] causal mask (upper triangular -1e9)
        Returns:
            hidden_states: [B, T_dec, d_model]
        """
        seq_len = text_emb.shape[1]
        x = text_emb + self.pos_emb[:, :seq_len, :]

        # 1. Causal Self-Attention
        if attn_mask is None and seq_len > 1:
            attn_mask = paddle.triu(paddle.full([seq_len, seq_len], -1e9, dtype="float32"), diagonal=1)

        h_self = self.norm1(x + self.self_attn(x, x, x, attn_mask=attn_mask))

        # 2. Cross-Attention with Visual Features
        h_cross = self.norm2(h_self + self.cross_attn(h_self, visual_feat, visual_feat))

        # 3. FFN
        out = self.norm3(h_cross + self.mlp(h_cross))
        return out


class MultiBranchPrediction(nn.Layer):
    """Multi-branch Prediction (MP) Block.
    
    L parallel linear projections predicting tokens y_{t+1} ... y_{t+L}
    from hidden state h_t.
    """

    def __init__(self, d_model: int = 120, vocab_size: int = 15, L: int = 4):
        super().__init__()
        self.L = L
        self.vocab_size = vocab_size
        self.branches = nn.LayerList([
            nn.Linear(d_model, vocab_size) for _ in range(L)
        ])

    def forward(self, hidden: paddle.Tensor) -> list[paddle.Tensor]:
        """
        Args:
            hidden: [B, T_dec, d_model]
        Returns:
            list of L tensors, each [B, T_dec, vocab_size]
        """
        return [branch(hidden) for branch in self.branches]


class FlexReaderHead(nn.Layer):
    """FlexReader Complete Decoding Head for Arbitrary-Length Recognition.
    
    Supports:
    - Parallel One-to-Many Multi-branch training
    - Dual CTC + Flex Multi-Branch mode or Standalone FlexReader mode
    - Adaptive Prefix Decoding (Algorithm 2) during inference
    """

    def __init__(
        self,
        in_channels: int = 120,
        out_channels_list: dict | None = None,
        out_channels: int | None = None,
        d_model: int = 120,
        nhead: int = 4,
        L: int = 4,
        max_text_length: int = 15,
        confidence_threshold: float = 0.80,
        vocab_size: int = 15,
        include_ctc: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.d_model = d_model
        self.L = L
        self.max_text_length = max_text_length
        self.confidence_threshold = confidence_threshold
        self.include_ctc = include_ctc

        # Resolve vocabulary sizes
        ctc_vocab = out_channels if out_channels is not None else 11
        if out_channels_list and "CTCLabelDecode" in out_channels_list:
            ctc_vocab = out_channels_list["CTCLabelDecode"]
        self.ctc_vocab = ctc_vocab

        gtc_vocab = vocab_size
        if out_channels_list and "NRTRLabelDecode" in out_channels_list:
            gtc_vocab = out_channels_list["NRTRLabelDecode"]
        self.gtc_vocab = gtc_vocab

        # Visual feature projection if dimension mismatch
        if in_channels != d_model:
            self.visual_proj = nn.Linear(in_channels, d_model)
        else:
            self.visual_proj = nn.Identity()

        # CTC Head for dual-alignment
        if include_ctc:
            self.ctc_fc = nn.Linear(in_channels, ctc_vocab)

        # Sub-string Perception
        self.char_embed = nn.Embedding(self.gtc_vocab + 2, d_model)
        self.sp_module = SubStringPerception(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=0.1,
            max_len=max_text_length + 2,
        )

        # Multi-Branch Prediction
        self.mp_module = MultiBranchPrediction(
            d_model=d_model,
            vocab_size=self.gtc_vocab,
            L=L,
        )

    def forward(self, x, targets=None):
        """Forward pass for training and inference.
        
        Args:
            x: Visual feature tensor [B, W, C] or [B, C, H, W]
            targets: Optional batch data (containing label_gtc and length)
        """
        # Format visual feature to [B, W, C]
        if isinstance(x, dict):
            feat = x.get("semantic", x.get("ctc_neck", None))
        else:
            feat = x

        if feat.ndim == 4:
            feat = paddle.mean(feat, axis=2).transpose([0, 2, 1])

        visual_feat = self.visual_proj(feat)

        head_out = {}

        if self.include_ctc:
            ctc_logits = self.ctc_fc(feat)
            head_out["ctc"] = ctc_logits

        if not self.training:
            # During evaluation, return ctc and visual_feat for post-processing
            head_out["visual_feat"] = visual_feat
            if self.include_ctc:
                return head_out["ctc"]
            return head_out

        # Training: Teacher-forced Multi-Branch Prediction
        if targets is not None:
            label_gtc = None
            lengths = None
            if isinstance(targets, (list, tuple)):
                for item in targets:
                    if item is not None and hasattr(item, "ndim"):
                        if item.ndim == 2 and item.dtype in (paddle.int64, paddle.int32):
                            label_gtc = item
                        elif item.ndim == 1 and item.dtype in (paddle.int64, paddle.int32):
                            lengths = item
            elif isinstance(targets, dict):
                label_gtc = targets.get("label_gtc")
                lengths = targets.get("length")

            if label_gtc is not None and lengths is not None:
                # Teacher forcing input: feed tokens up to max sequence length in batch
                max_len = int(paddle.max(lengths).item()) + 1
                max_len = min(max_len, label_gtc.shape[1] - 1)
                max_len = max(max_len, 1)

                input_tokens = label_gtc[:, :max_len]
                token_emb = self.char_embed(input_tokens)

                # Sub-string perception forward
                hidden = self.sp_module(token_emb, visual_feat)
                branch_logits = self.mp_module(hidden)
                head_out["flex_branches"] = branch_logits

        return head_out

    def decode_adaptive_prefix(
        self,
        visual_feat: paddle.Tensor,
        char_dict: list[str],
        confidence_threshold: float | None = None,
        max_text_length: int | None = None,
    ) -> list[str]:
        """Adaptive Prefix Decoding (Algorithm 2 from FlexReader)."""
        tau = confidence_threshold or self.confidence_threshold
        max_len = max_text_length or self.max_text_length
        L = self.L

        BOS = 2
        EOS = 3

        if isinstance(visual_feat, dict):
            visual_feat = visual_feat.get("semantic", list(visual_feat.values())[-1])

        if visual_feat.ndim == 4:
            visual_feat = paddle.mean(visual_feat, axis=2).transpose([0, 2, 1])
        visual_feat = self.visual_proj(visual_feat)

        b_size = visual_feat.shape[0]
        results = []

        for b in range(b_size):
            feat_b = visual_feat[b:b + 1]
            tokens = [BOS]
            t = 0

            while t < max_len:
                seq = paddle.to_tensor([tokens], dtype="int64")
                token_emb = self.char_embed(seq)
                hidden = self.sp_module(token_emb, feat_b)
                h_t = hidden[:, -1:, :]

                branch_logits = self.mp_module(h_t)

                branch_preds = []
                branch_confs = []
                for n in range(L):
                    logits_n = branch_logits[n][0, 0]
                    probs_n = F.softmax(logits_n, axis=-1)
                    best_id = int(paddle.argmax(probs_n).item())
                    best_p = float(probs_n[best_id].item())
                    branch_preds.append(best_id)
                    branch_confs.append(best_p)

                # Find first low-confidence prediction
                low_conf_idx = None
                for i, p in enumerate(branch_confs):
                    if p < tau:
                        low_conf_idx = i
                        break

                if low_conf_idx is None:
                    stride = L
                else:
                    stride = max(1, low_conf_idx)

                committed = branch_preds[:stride]
                tokens.extend(committed)

                if EOS in committed:
                    break

                t += stride

            # Convert token IDs to characters
            text_chars = []
            for tok in tokens[1:]:
                if tok == EOS:
                    break
                # Special tokens: 0=blank, 1=<unk>, 2=<s>, 3=</s>, 4..13='0'..'9'
                if tok >= 4 and tok - 4 < len(char_dict):
                    text_chars.append(char_dict[tok - 4])

            results.append("".join(text_chars))

        return results


class FlexReaderDecoder(nn.Layer):
    """Sub-string Perception + Multi-branch Prediction Decoder from FlexReader (arXiv:2610.41426).

    Designed to serve as the GTC/autoregressive decoder branch in MultiHead/PacerMultiHead,
    replacing NRTRHead.
    """

    def __init__(
        self,
        in_channels: int = 120,
        out_channels_list: dict | None = None,
        d_model: int = 120,
        nhead: int = 4,
        L: int = 4,
        max_text_length: int = 15,
        confidence_threshold: float = 0.80,
        vocab_size: int = 15,
        **kwargs,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.d_model = d_model
        self.L = L
        self.max_text_length = max_text_length
        self.confidence_threshold = confidence_threshold

        gtc_vocab = vocab_size
        if out_channels_list and "NRTRLabelDecode" in out_channels_list:
            gtc_vocab = out_channels_list["NRTRLabelDecode"]
        self.gtc_vocab = gtc_vocab

        if in_channels != d_model:
            self.visual_proj = nn.Linear(in_channels, d_model)
        else:
            self.visual_proj = nn.Identity()

        self.char_embed = nn.Embedding(self.gtc_vocab + 2, d_model)
        self.sp_module = SubStringPerception(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=0.1,
            max_len=max_text_length + 2,
        )
        self.mp_module = MultiBranchPrediction(
            d_model=d_model,
            vocab_size=self.gtc_vocab,
            L=L,
        )

    def forward(self, visual_feat: paddle.Tensor, targets=None) -> list[paddle.Tensor] | None:
        """Forward pass for multi-branch prediction given visual features and target context."""
        if visual_feat.ndim == 4:
            visual_feat = paddle.mean(visual_feat, axis=2).transpose([0, 2, 1])
        elif visual_feat.ndim == 3 and visual_feat.shape[1] == self.in_channels and visual_feat.shape[2] != self.in_channels:
            visual_feat = visual_feat.transpose([0, 2, 1])

        feat = self.visual_proj(visual_feat)

        if targets is None:
            return None

        label_gtc = None
        lengths = None
        if isinstance(targets, (list, tuple)):
            for item in targets:
                if item is not None and hasattr(item, "ndim"):
                    if item.ndim == 2 and item.dtype in (paddle.int64, paddle.int32):
                        label_gtc = item
                    elif item.ndim == 1 and item.dtype in (paddle.int64, paddle.int32):
                        lengths = item
        elif isinstance(targets, dict):
            label_gtc = targets.get("label_gtc")
            lengths = targets.get("length")

        if label_gtc is not None and lengths is not None:
            max_len = int(paddle.max(lengths).item()) + 1
            max_len = min(max_len, label_gtc.shape[1] - 1)
            max_len = max(max_len, 1)

            input_tokens = label_gtc[:, :max_len]
            token_emb = self.char_embed(input_tokens)

            hidden = self.sp_module(token_emb, feat)
            branch_logits = self.mp_module(hidden)
            return branch_logits

        return None

    def decode_adaptive_prefix(
        self,
        visual_feat: paddle.Tensor,
        char_dict: list[str],
        confidence_threshold: float | None = None,
        max_text_length: int | None = None,
    ) -> list[str]:
        """Adaptive Prefix Decoding (Algorithm 2 from FlexReader)."""
        tau = confidence_threshold or self.confidence_threshold
        max_len = max_text_length or self.max_text_length
        L = self.L

        BOS = 2
        EOS = 3

        if visual_feat.ndim == 4:
            visual_feat = paddle.mean(visual_feat, axis=2).transpose([0, 2, 1])
        elif visual_feat.ndim == 3 and visual_feat.shape[1] == self.in_channels and visual_feat.shape[2] != self.in_channels:
            visual_feat = visual_feat.transpose([0, 2, 1])

        feat = self.visual_proj(visual_feat)
        b_size = feat.shape[0]
        results = []

        for b in range(b_size):
            feat_b = feat[b:b + 1]
            tokens = [BOS]
            t = 0

            while t < max_len:
                seq = paddle.to_tensor([tokens], dtype="int64")
                token_emb = self.char_embed(seq)
                hidden = self.sp_module(token_emb, feat_b)
                h_t = hidden[:, -1:, :]

                branch_logits = self.mp_module(h_t)

                branch_preds = []
                branch_confs = []
                for n in range(L):
                    logits_n = branch_logits[n][0, 0]
                    probs_n = F.softmax(logits_n, axis=-1)
                    best_id = int(paddle.argmax(probs_n).item())
                    best_p = float(probs_n[best_id].item())
                    branch_preds.append(best_id)
                    branch_confs.append(best_p)

                low_conf_idx = None
                for i, p in enumerate(branch_confs):
                    if p < tau:
                        low_conf_idx = i
                        break

                if low_conf_idx is None:
                    stride = L
                else:
                    stride = max(1, low_conf_idx)

                committed = branch_preds[:stride]
                tokens.extend(committed)

                if EOS in committed:
                    break

                t += stride

            text_chars = []
            for tok in tokens[1:]:
                if tok == EOS:
                    break
                if tok >= 4 and tok - 4 < len(char_dict):
                    text_chars.append(char_dict[tok - 4])

            results.append("".join(text_chars))

        return results

