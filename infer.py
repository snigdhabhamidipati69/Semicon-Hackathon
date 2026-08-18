"""
infer.py — folder-to-folder deterministic inference CLI.

    python infer.py --input_dir ./bad --output_dir ./good --weights model.pt

Contract (per spec):
  * Exactly one output image per readable input image, same filename.
  * No extra files written to output_dir (no residual/uncertainty maps,
    no logs, no metadata) — those are presentation-only, generated
    elsewhere if needed, never dropped in the grader's output directory.
  * Deterministic: eval mode, inference_mode(), no random TTA, no dropout.
  * GPU used when available, CPU fallback otherwise, silently and
    correctly — output must be numerically consistent either way modulo
    normal floating point nondeterminism.
  * Fails loudly and specifically on unreadable/malformed files, but does
    NOT abort the whole batch — it reports the failure and continues, so
    one bad file doesn't zero out an otherwise-successful run. Exit code
    is non-zero if any file failed.
  * Odd input dimensions: rejected by default with a clear message, unless
    --allow_odd is passed (reflect-pad + crop back after inference).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from model import build_model
from utils import (
    ImageContractError,
    crop_to_shape,
    is_supported_file,
    load_image,
    pad_to_even,
    save_image,
    validate_dimensions,
)


def parse_args():
    p = argparse.ArgumentParser(description="Blind denoise + 2x SR inference")
    p.add_argument("--input_dir", type=Path, required=True)
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument(
        "--allow_odd",
        action="store_true",
        help="Reflect-pad odd-dimension inputs to even size and crop back "
        "after inference, instead of rejecting them.",
    )
    p.add_argument(
        "--allow_rgb_conversion",
        action="store_true",
        help="Apply documented BT.601 grayscale conversion to RGB inputs "
        "instead of rejecting them.",
    )
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    return p.parse_args()


def resolve_device(choice: str) -> torch.device:
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda requested but CUDA is not available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(weights_path: Path, device: torch.device):
    checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
    config = checkpoint.get("config")
    if config is None:
        raise SystemExit(
            f"'{weights_path}' has no embedded config. This CLI requires "
            f"checkpoints saved by train.py (config-embedded)."
        )
    model = build_model(config).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, config


def set_deterministic():
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


@torch.inference_mode()
def run_single(model, device, in_path: Path, out_path: Path, allow_odd: bool, allow_rgb: bool):
    loaded = load_image(in_path, allow_rgb_conversion=allow_rgb)
    validate_dimensions(loaded.height, loaded.width, allow_odd=allow_odd)

    arr = loaded.array
    orig_h, orig_w = loaded.height, loaded.width
    pad_h = pad_w = 0
    if allow_odd:
        arr, pad_h, pad_w = pad_to_even(arr)

    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).float().to(device)
    pred = model(tensor)
    pred_np = pred.squeeze(0).squeeze(0).cpu().numpy()

    if pad_h or pad_w:
        pred_np = crop_to_shape(pred_np, orig_h * 2, orig_w * 2)

    save_image(pred_np, loaded.native_dtype, loaded.native_max, out_path)


def main():
    args = parse_args()

    if not args.input_dir.is_dir():
        raise SystemExit(f"--input_dir '{args.input_dir}' is not a directory")
    if not args.weights.is_file():
        raise SystemExit(f"--weights '{args.weights}' not found")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    set_deterministic()
    device = resolve_device(args.device)
    model, config = load_model(args.weights, device)
    print(
        f"[infer] device={device} arch={config.get('arch_version', 'unknown')} "
        f"params={model.count_parameters():,}"
    )

    input_files = sorted(
        p for p in args.input_dir.iterdir() if p.is_file() and is_supported_file(p)
    )
    if not input_files:
        print(
            f"[infer] WARNING: no supported files found in '{args.input_dir}' "
            f"(supported: .png, .tif, .tiff)",
            file=sys.stderr,
        )

    n_ok, n_fail = 0, 0
    for in_path in input_files:
        out_path = args.output_dir / in_path.name
        try:
            run_single(
                model, device, in_path, out_path,
                allow_odd=args.allow_odd, allow_rgb=args.allow_rgb_conversion,
            )
            n_ok += 1
        except ImageContractError as e:
            print(f"[infer] FAILED '{in_path.name}': {e}", file=sys.stderr)
            n_fail += 1
        except Exception as e:  # noqa: BLE001
            print(f"[infer] FAILED '{in_path.name}': unexpected error: {e}", file=sys.stderr)
            n_fail += 1

    print(f"[infer] done: {n_ok} succeeded, {n_fail} failed, out_dir={args.output_dir}")
    if n_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
