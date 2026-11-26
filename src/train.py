#!/usr/bin/env python3
"""Train MeterFlex (M0, M1, M2, M3, or 1D-Mixer-Only) on local water-meter manifests."""
import argparse
import os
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
PPOCR_DIR = REPO_ROOT / "vendor" / "PaddleOCR"
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(PPOCR_DIR))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-c", "--config", required=True, help="Path to YAML config (e.g. configs/meterflex_m2.yml)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--r0", action="store_true", help="Disable PARN vertical row attention (1D-Mixer-Only)")
    ap.add_argument("-o", "--override", nargs="*", default=[], help="Additional PaddleOCR -o key=value overrides")
    args = ap.parse_args()

    if args.r0:
        from meterflex.neck import PARNResidualNeck
        PARNResidualNeck.forward = PARNResidualNeck.forward_1d_only

    overrides = [f"Global.seed={args.seed}"] + list(args.override)
    sys.argv = [str(PPOCR_DIR / "tools" / "train.py"), "-c", args.config, "-o"] + overrides

    import runpy
    os.chdir(str(REPO_ROOT))
    runpy.run_path(str(PPOCR_DIR / "tools" / "train.py"), run_name="__main__")


if __name__ == "__main__":
    main()
