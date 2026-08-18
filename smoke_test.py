"""
smoke_test.py — CPU-only sanity check for the two supported input sizes.

Does NOT require a trained model.pt: builds a freshly-initialized model,
runs synthetic images of both required sizes through the full infer.py
path (contract validation, forward pass, save), and checks:
  - output file exists, has the expected 2x dimensions
  - output dtype matches input dtype (bit depth preserved)
  - output values are within the valid range (no clipping violations)
  - odd-dimension input is rejected by default, accepted with --allow_odd
  - no extra files appear in the output directory

Run:
    python smoke_test.py
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))

from infer import run_single, set_deterministic  # noqa: E402
from model import DEFAULT_CONFIG, build_model  # noqa: E402
from utils import ImageContractError, load_image  # noqa: E402

REQUIRED_SIZES = [(128, 128), (256, 256)]  # -> 256x256, 512x512


def make_test_image(path: Path, h: int, w: int, dtype=np.uint8, seed: int = 0):
    rng = np.random.default_rng(seed)
    if dtype == np.uint8:
        arr = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
    else:
        arr = rng.integers(0, 65536, size=(h, w), dtype=np.uint16)
    Image.fromarray(arr).save(path)


def main():
    device = torch.device("cpu")
    set_deterministic()

    model = build_model(dict(DEFAULT_CONFIG)).to(device)
    model.eval()

    tmp = Path(tempfile.mkdtemp(prefix="microsr_smoke_"))
    out_dir = tmp / "out"
    out_dir.mkdir()

    failures = []

    try:
        for (h, w) in REQUIRED_SIZES:
            in_path = tmp / f"test_{h}x{w}.png"
            make_test_image(in_path, h, w)
            out_path = out_dir / in_path.name

            run_single(model, device, in_path, out_path, allow_odd=False, allow_rgb=False)

            if not out_path.exists():
                failures.append(f"{h}x{w}: output file not created")
                continue

            result = load_image(out_path)
            exp_h, exp_w = h * 2, w * 2
            if (result.height, result.width) != (exp_h, exp_w):
                failures.append(
                    f"{h}x{w}: expected output {exp_h}x{exp_w}, got "
                    f"{result.height}x{result.width}"
                )
            if result.native_dtype != np.dtype(np.uint8):
                failures.append(f"{h}x{w}: expected dtype uint8, got {result.native_dtype}")
            if result.array.min() < 0.0 or result.array.max() > 1.0:
                failures.append(f"{h}x{w}: output outside valid [0,1] range after load")
            print(f"[smoke] {h}x{w} -> {result.height}x{result.width}: OK")

        # Odd-dimension rejection test
        odd_path = tmp / "odd_127x64.png"
        make_test_image(odd_path, 127, 64)
        odd_out = out_dir / odd_path.name
        rejected = False
        try:
            run_single(model, device, odd_path, odd_out, allow_odd=False, allow_rgb=False)
        except ImageContractError:
            rejected = True
        if not rejected:
            failures.append("odd dimensions were not rejected by default")
        else:
            print("[smoke] odd dimensions correctly rejected by default")

        # Odd-dimension accepted with allow_odd
        run_single(model, device, odd_path, odd_out, allow_odd=True, allow_rgb=False)
        odd_result = load_image(odd_out)
        if (odd_result.height, odd_result.width) != (254, 128):
            failures.append(
                f"odd allow_odd: expected 254x128, got "
                f"{odd_result.height}x{odd_result.width}"
            )
        else:
            print("[smoke] odd dimensions handled correctly with --allow_odd")

        # Extra-files check: output dir should contain exactly what we wrote
        expected_names = {f"test_{h}x{w}.png" for (h, w) in REQUIRED_SIZES}
        expected_names.add("odd_127x64.png")
        actual_names = {p.name for p in out_dir.iterdir()}
        if actual_names != expected_names:
            failures.append(
                f"output_dir contains unexpected files: "
                f"{actual_names - expected_names}"
            )
        else:
            print("[smoke] no extra files written to output dir")

    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    if failures:
        print("\n[smoke] FAILED:")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)

    print("\n[smoke] all checks passed")


if __name__ == "__main__":
    main()
