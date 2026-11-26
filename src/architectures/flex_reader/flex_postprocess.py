"""FlexAdaptivePrefixDecode: Post-processor for FlexReader.

Implements PaddleOCR-compatible post-processing interface:
    decode(preds) -> list of (text, confidence) tuples
"""

from __future__ import annotations

import paddle
import numpy as np
from ppocr.postprocess.rec_postprocess import BaseRecLabelDecode


class FlexAdaptivePrefixDecode(BaseRecLabelDecode):
    """Post-processor for FlexReader Adaptive Prefix Decoding."""

    def __init__(
        self,
        character_dict_path: str | None = None,
        use_space_char: bool = False,
        confidence_threshold: float = 0.80,
        max_text_length: int = 15,
        **kwargs,
    ):
        super().__init__(character_dict_path, use_space_char)
        self.confidence_threshold = confidence_threshold
        self.max_text_length = max_text_length

    def add_special_char(self, dict_character: list[str]) -> list[str]:
        # FlexReader follows NRTR special char layout:
        # index 0: blank, 1: <unk>, 2: <s> (BOS), 3: </s> (EOS)
        return ["blank", "<unk>", "<s>", "</s>"] + dict_character

    def __call__(self, preds, label=None, *args, **kwargs):
        """
        Args:
            preds: Can be:
                - Dict containing 'visual_feat' or 'flex_head' module to run APD
                - CTC predictions tensor [B, T, C] (as fallback)
        """
        # If preds is a tensor, fallback to standard CTC greedy decode
        if isinstance(preds, (paddle.Tensor, np.ndarray)):
            if isinstance(preds, paddle.Tensor):
                preds = preds.numpy()
            preds_idx = preds.argmax(axis=2)
            preds_prob = preds.max(axis=2)
            text_list = []
            for b in range(preds_idx.shape[0]):
                chars = []
                conf_list = []
                last_idx = 0
                for t in range(preds_idx.shape[1]):
                    idx = preds_idx[b, t]
                    if idx != 0 and idx != last_idx and idx < len(self.character):
                        chars.append(self.character[idx])
                        conf_list.append(preds_prob[b, t])
                    last_idx = idx
                text = "".join(chars)
                conf = float(np.mean(conf_list)) if conf_list else 0.0
                text_list.append((text, conf))
            return text_list

        # If preds is a dict with decoded strings
        if isinstance(preds, dict) and "predictions" in preds:
            return preds["predictions"]

        return [("", 0.0)]


class FlexAutoregressiveDecode(BaseRecLabelDecode):
    """Decode CTC-free left-to-right token IDs and NRTR ground-truth labels."""

    PAD_ID = 0
    UNK_ID = 1
    BOS_ID = 2
    EOS_ID = 3

    def __init__(self, character_dict_path=None, use_space_char=False, **kwargs):
        super().__init__(character_dict_path, use_space_char)

    def add_special_char(self, dict_character: list[str]) -> list[str]:
        # Keep the token layout used by NRTRLabelEncode: PAD, UNK, BOS, EOS.
        return ["blank", "<unk>", "<s>", "</s>"] + dict_character

    @staticmethod
    def _to_numpy(value):
        if isinstance(value, paddle.Tensor):
            return value.numpy()
        return np.asarray(value)

    def _decode_batch(self, token_ids, token_confidence=None):
        token_ids = self._to_numpy(token_ids)
        if token_confidence is not None:
            token_confidence = self._to_numpy(token_confidence)

        decoded = []
        for batch_idx, sequence in enumerate(token_ids):
            chars = []
            confidences = []
            for step, token in enumerate(sequence):
                token = int(token)
                if token == self.EOS_ID:
                    break
                if token in (self.PAD_ID, self.UNK_ID, self.BOS_ID):
                    continue
                if token < 0 or token >= len(self.character):
                    continue
                chars.append(self.character[token])
                if token_confidence is not None:
                    confidences.append(float(token_confidence[batch_idx][step]))

            confidence = float(np.mean(confidences)) if confidences else 0.0
            decoded.append(("".join(chars), confidence))
        return decoded

    def __call__(self, preds, label=None, *args, **kwargs):
        if not isinstance(preds, dict):
            raise TypeError(
                "FlexAutoregressiveDecode expects token_ids or ar_logits; "
                "CTC tensors are not supported")

        token_confidence = preds.get("token_confidence")
        if "token_ids" in preds:
            token_ids = preds["token_ids"]
        elif "ar_logits" in preds:
            logits = self._to_numpy(preds["ar_logits"])
            shifted = logits - logits.max(axis=-1, keepdims=True)
            probs = np.exp(shifted)
            probs = probs / np.maximum(probs.sum(axis=-1, keepdims=True), 1e-12)
            token_ids = probs.argmax(axis=-1)
            token_confidence = probs.max(axis=-1)
        else:
            raise KeyError(
                "FlexAutoregressiveDecode requires 'token_ids' or 'ar_logits'")

        text = self._decode_batch(token_ids, token_confidence)
        if label is None:
            return text
        labels = self._decode_batch(label)
        return text, labels
