#!/usr/bin/env python3
"""Unit tests and checkpoint compatibility verification for MeterFlex."""
import os
import sys
import unittest
from pathlib import Path
import numpy as np

if not hasattr(np, "sctypes"):
    np.sctypes = {
        "int": [np.int32, np.int64],
        "uint": [np.uint8],
        "float": [np.float16, np.float32, np.float64],
        "complex": [np.complex64, np.complex128],
        "others": [bool, object, bytes, str, np.void],
    }

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "vendor" / "PaddleOCR"))

import paddle
import yaml
from ppocr.modeling.architectures import build_model
from meterflex.neck import PARNResidualNeck
from meterflex.decoder import MeterFlexHead, MeterFlexDecode
from meterflex.losses import MeterFlexLoss


class TestMeterFlexModules(unittest.TestCase):
    def setUp(self):
        paddle.set_device("cpu")

    def test_parn_zero_init_and_shapes(self):
        parn = PARNResidualNeck(sequence_dim=384, high_res_channels=128, hidden_dim=64, kernel_size=3)
        parn.eval()
        seq = paddle.randn([2, 40, 384])
        hr = paddle.randn([2, 128, 12, 40])
        with paddle.no_grad():
            out = parn(seq, hr)
            out_1d = parn.forward_1d_only(seq, hr)
        self.assertEqual(tuple(out.shape), (2, 40, 384))
        self.assertEqual(tuple(out_1d.shape), (2, 40, 384))
        # Zero-init gamma=0 -> exact identity at step 0
        self.assertTrue(np.allclose(out.numpy(), seq.numpy(), atol=1e-6))

    def test_head_train_and_consensus_eval(self):
        head = MeterFlexHead(in_channels=480, d_model=384, num_heads=12, num_layers=4, ffn_dim=1536, num_mp_heads=3)
        feats = {
            "semantic": paddle.randn([2, 480, 1, 40]),
            "high_res": paddle.randn([2, 128, 12, 40]),
        }
        # Train mode (teacher-forced)
        head.train()
        label = paddle.to_tensor([[2, 4, 5, 6, 3, 0, 0, 0, 0, 0], [2, 7, 8, 3, 0, 0, 0, 0, 0, 0]], dtype="int64")
        lengths = paddle.to_tensor([3, 2], dtype="int64")
        vr = paddle.to_tensor([1.0, 0.8], dtype="float32")
        out_tr = head(feats, targets=[None, label, lengths, vr])
        self.assertEqual(tuple(out_tr["ar_logits"].shape), (2, 9, 15))
        self.assertEqual(len(out_tr["mp_logits"]), 2)

        # Eval mode (stride-1 consensus)
        head.eval()
        with paddle.no_grad():
            out_ev = head(feats, targets=[None, None, None, vr])
        self.assertIn("token_ids", out_ev)
        self.assertIn("token_confidence", out_ev)
        self.assertIn("view_agreement", out_ev)

    def test_loss_and_postprocess(self):
        loss_fn = MeterFlexLoss(anneal_start_step=10, anneal_end_step=20)
        logits1 = paddle.randn([2, 9, 15])
        mp_logits = [paddle.randn([2, 9, 15]), paddle.randn([2, 9, 15])]
        label = paddle.to_tensor([[2, 4, 5, 6, 3, 0, 0, 0, 0, 0], [2, 7, 8, 3, 0, 0, 0, 0, 0, 0]], dtype="int64")
        length = paddle.to_tensor([3, 2], dtype="int64")
        losses = loss_fn({"ar_logits": logits1, "mp_logits": mp_logits}, [None, label, length])
        self.assertGreater(float(losses["loss"].item()), 0.0)

        dec = MeterFlexDecode(character_dict_path=str(REPO_ROOT / "configs" / "digits.txt"))
        preds = dec({"token_ids": np.array([[2, 4, 5, 6, 3, 0]]), "token_confidence": np.array([[1.0, 0.9, 0.9, 0.9, 0.9, 0.0]])})
        self.assertEqual(preds[0][0], "012")
        self.assertAlmostEqual(preds[0][1], 0.9, places=5)

    def test_checkpoint_state_dict_compatibility(self):
        ckpt_path = os.environ.get("METERFLEX_TEST_CKPT", "")
        if not ckpt_path or not Path(ckpt_path).is_file():
            self.skipTest("Set METERFLEX_TEST_CKPT to verify checkpoint loading")
        cfg = yaml.safe_load((REPO_ROOT / "configs" / "meterflex_m2.yml").read_text())
        arch = cfg["Architecture"]
        arch.pop("Teacher", None)
        arch["Head"]["out_channels"] = 14
        model = build_model(arch)
        state = paddle.load(ckpt_path)
        own = model.state_dict()
        matched = {
            k: paddle.to_tensor(np.asarray(v.numpy() if hasattr(v, "numpy") else v), dtype=own[k].dtype)
            for k, v in state.items()
            if k in own and tuple(own[k].shape) == tuple(v.shape)
        }
        missing = [k for k in own if k not in matched]
        unexpected = [k for k in state if k not in own]
        self.assertEqual(missing, [], f"Missing keys: {missing}")
        self.assertEqual(unexpected, [], f"Unexpected keys: {unexpected}")
        model.set_state_dict(matched)
        model.eval()
        with paddle.no_grad():
            out = model(paddle.randn([1, 3, 48, 320]), data=[None, None, None, paddle.to_tensor([1.0], dtype="float32")])
        self.assertIn("token_ids", out)


if __name__ == "__main__":
    unittest.main()
