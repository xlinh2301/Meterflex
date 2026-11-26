"""Post-processor for MeterFlex CTC-free autoregressive token decoding."""

from __future__ import annotations

import numpy as np
import paddle
from ppocr.postprocess.rec_postprocess import BaseRecLabelDecode


class MeterFlexDecode(BaseRecLabelDecode):
    """Decode MeterFlex token IDs (and NRTR ground-truth labels) into digit strings."""

    PAD_ID = 0
    UNK_ID = 1
    BOS_ID = 2
    EOS_ID = 3

    def __init__(self, character_dict_path=None, use_space_char: bool = False, **kwargs):
        super().__init__(character_dict_path, use_space_char)

    def add_special_char(self, dict_character: list[str]) -> list[str]:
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
            raise TypeError("MeterFlexDecode expects a dict containing 'token_ids' or 'ar_logits'")

        if "token_ids" in preds:
            pred_list = self._decode_batch(preds["token_ids"], preds.get("token_confidence"))
        elif "ar_logits" in preds:
            logits = self._to_numpy(preds["ar_logits"])
            token_ids = logits.argmax(axis=-1)
            probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
            probs = probs / np.maximum(probs.sum(axis=-1, keepdims=True), 1e-12)
            pred_list = self._decode_batch(token_ids, probs.max(axis=-1))
        else:
            raise KeyError("MeterFlexDecode expects 'token_ids' or 'ar_logits' in preds")

        if label is None:
            return pred_list
        label_list = self._decode_batch(label)
        return pred_list, label_list
