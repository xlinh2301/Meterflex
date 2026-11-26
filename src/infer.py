#!/usr/bin/env python3
"""Standalone MeterFlex inference and smoke-test utility."""
import argparse
import sys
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

import paddle
from architectures.pacer_net_v2.parn import PARNResidualNeck


def run_smoke_test():
    """Verify PARNResidualNeck forward pass with synthetic tensors (CPU)."""
    paddle.set_device("cpu")
    parn = PARNResidualNeck(sequence_dim=384, high_res_channels=128, hidden_dim=64, kernel_size=3)
    parn.eval()
    seq = paddle.randn([2, 40, 384])
    high_res = paddle.randn([2, 128, 12, 40])
    with paddle.no_grad():
        out = parn(seq, high_res)
    assert tuple(out.shape) == (2, 40, 384), f"Unexpected shape: {out.shape}"
    print(f"[SMOKE TEST PASSED] PARNResidualNeck output shape: {tuple(out.shape)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke-test", action="store_true", help="Run CPU forward-pass smoke test")
    args = ap.parse_args()
    if args.smoke_test:
        run_smoke_test()
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
