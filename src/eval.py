#!/usr/bin/env python3
"""Evaluate a trained MeterFlex checkpoint on a manifest and optionally export prediction CSV."""
import argparse
import csv
import json
import sys
from pathlib import Path
import cv2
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
PPOCR_DIR = REPO_ROOT / "vendor" / "PaddleOCR"
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(PPOCR_DIR))

import paddle
import yaml
from ppocr.data.imaug import RecResizeImg
from ppocr.modeling.architectures import build_model


def decode_tokens(token_ids):
    out = []
    for row in token_ids:
        chars = []
        for token in row:
            t = int(token)
            if t == 3:  # <eos>
                break
            if t >= 4:
                chars.append(str(t - 4))
        out.append("".join(chars))
    return out


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        return levenshtein(b, a)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            curr.append(min(prev[j + 1] + 1, curr[j] + 1, prev[j] + (ca != cb)))
        prev = curr
    return prev[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-c", "--config", required=True, help="Path to YAML config (e.g. configs/meterflex_m2.yml)")
    ap.add_argument("--checkpoint", required=True, help="Path to .pdparams checkpoint")
    ap.add_argument("--manifest", required=True, help="Tab-separated manifest (rel_path<TAB>label)")
    ap.add_argument("--image-root", required=True, help="Root directory containing crop images")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--r0", action="store_true", help="Disable PARN row attention (1D-Mixer-Only)")
    ap.add_argument("--out-csv", default=None, help="Optional path to save per-image predictions CSV")
    args = ap.parse_args()

    if args.r0:
        from architectures.pacer_net_v2.parn import PARNResidualNeck

        def _forward_no_row(self, sequence, high_res):
            hidden = self.sequence_projection(sequence)
            mixed = self.horizontal_mixer(hidden.transpose([0, 2, 1])).transpose([0, 2, 1])
            mixed = mixed + self.channel_mixer(mixed)
            return sequence + self.gamma * self.output_projection(mixed)

        PARNResidualNeck.forward = _forward_no_row

    paddle.set_device(args.device)
    cfg = yaml.safe_load(Path(args.config).read_text())
    arch = cfg["Architecture"]
    arch.pop("Teacher", None)
    arch["Head"]["out_channels"] = 14

    model = build_model(arch)
    state = paddle.load(args.checkpoint)
    own = model.state_dict()
    model.set_state_dict({
        k: paddle.to_tensor(np.asarray(v.numpy() if hasattr(v, "numpy") else v), dtype=own[k].dtype)
        for k, v in state.items() if k in own and tuple(own[k].shape) == tuple(v.shape)
    })
    model.eval()

    rows = [tuple(l.strip().split("\t", 1)) for l in Path(args.manifest).read_text().splitlines() if "\t" in l]
    resize = RecResizeImg(image_shape=[3, 48, 320])
    img_root = Path(args.image_root)

    preds, golds, imgs_rel = [], [], []
    for s in range(0, len(rows), args.batch_size):
        chunk = rows[s:s + args.batch_size]
        imgs, ratios = [], []
        for rel, gold in chunk:
            im = cv2.imread(str(img_root / rel))
            if im is None:
                raise FileNotFoundError(img_root / rel)
            out = resize({"image": im})
            imgs.append(out["image"])
            ratios.append(out["valid_ratio"])
            imgs_rel.append(rel)
            golds.append(gold)
        x = paddle.to_tensor(np.stack(imgs).astype("float32"))
        vr = paddle.to_tensor(np.asarray(ratios, dtype="float32"))
        with paddle.no_grad():
            toks = model(x, data=[None, None, None, vr])["token_ids"].numpy()
        preds.extend(decode_tokens(toks))

    correct = sum(p == g for p, g in zip(preds, golds))
    ed = sum(levenshtein(p, g) for p, g in zip(preds, golds))
    chars = sum(len(g) for g in golds)
    summary = {
        "n": len(rows),
        "correct": correct,
        "em_pct": round(100.0 * correct / len(rows), 4),
        "cer_pct": round(100.0 * ed / chars, 4) if chars else 0.0,
    }
    print(json.dumps(summary, indent=2))

    if args.out_csv:
        out_p = Path(args.out_csv)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image", "gold", "pred", "correct"])
            for rel, g, p in zip(imgs_rel, golds, preds):
                w.writerow([rel, g, p, int(p == g)])


if __name__ == "__main__":
    main()
