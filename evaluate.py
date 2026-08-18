from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from model import build_model


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run inference on .npy microscopy images."
    )
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()

    if not args.input_dir.is_dir():
        raise SystemExit(f"Input directory not found: {args.input_dir}")

    if not args.weights.is_file():
        raise SystemExit(f"Weights file not found: {args.weights}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[evaluate] device: {device}")

    checkpoint = torch.load(
        args.weights,
        map_location=device,
        weights_only=False,
    )

    config = checkpoint["config"]

    model = build_model(config).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    input_files = sorted(args.input_dir.glob("*.npy"))

    if not input_files:
        raise SystemExit("No .npy files found in input directory.")

    print(f"[evaluate] found {len(input_files)} input files")

    successful = 0

    with torch.inference_mode():
        for input_path in input_files:
            try:
                arr = np.load(input_path).astype(np.float32)

                if arr.ndim != 2:
                    raise ValueError(
                        f"Expected 2D array, got shape {arr.shape}"
                    )

                tensor = (
                    torch.from_numpy(arr)
                    .unsqueeze(0)
                    .unsqueeze(0)
                    .to(device)
                )

                prediction = model(tensor)

                output = (
                    prediction.squeeze(0)
                    .squeeze(0)
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )

                output_path = args.output_dir / input_path.name
                np.save(output_path, output)

                successful += 1

            except Exception as exc:
                print(
                    f"[evaluate] FAILED {input_path.name}: {exc}"
                )

    print(
        f"[evaluate] completed: "
        f"{successful}/{len(input_files)} files"
    )


if __name__ == "__main__":
    main()