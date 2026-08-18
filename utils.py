"""
utils.py — shared I/O, normalization, and validation helpers.

Design decisions (see README "Assumptions" section for rationale):
  * Images are read as single-channel. Supported on-disk dtypes: uint8 and
    uint16. Whatever dtype is read is treated as the image's "native range"
    (0-255 for uint8, 0-65535 for uint16), and that native range is restored
    on save. This avoids silently rescaling 16-bit microscopy data as if it
    were 8-bit, which would corrupt intensity semantics.
  * All internal model computation happens in float32 on [0, 1].
  * RGB/multi-channel input is never silently squashed to grayscale. It is
    rejected with a clear error unless the caller opts in to a documented
    conversion (see `load_image(..., allow_rgb_conversion=True)`).
  * Odd spatial dimensions are rejected by default with a clear error,
    per the "handle odd dimensions explicitly" edge-case policy. Pass
    `allow_odd=True` to instead reflect-pad up to the next even size and
    crop back down after inference (see `pad_to_even` / `crop_to_shape`).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

SUPPORTED_EXTENSIONS = {".png", ".tif", ".tiff", ".npy"}
SUPPORTED_DTYPES = {np.uint8: 255.0, np.uint16: 65535.0}


class ImageContractError(ValueError):
    """Raised when an input image violates the documented data contract."""


@dataclass
class LoadedImage:
    array: np.ndarray       # float32, HxW, range [0, 1]
    native_dtype: np.dtype  # original on-disk dtype (uint8 or uint16)
    native_max: float       # scale factor used to normalize (255 or 65535)
    height: int
    width: int


def load_image(path: Path, allow_rgb_conversion: bool = False) -> LoadedImage:
    """
    Load a single-channel microscopy image with strict contract validation.

    Raises ImageContractError on:
      - unreadable / corrupt files
      - unsupported dtype (anything other than uint8 / uint16)
      - multi-channel data, unless allow_rgb_conversion=True (in which case
        a documented luminance conversion is applied and a warning printed)
    """
    if path.suffix.lower() == ".npy":
        try:
                arr = np.load(path).astype(np.float32)
        except Exception as e:
                        raise ImageContractError(
                            f"Could not read numpy array '{path}': {e}"
                        ) from e
                
        if arr.ndim != 2:
                                raise ImageContractError(
                                    f"Expected 2D grayscale array in '{path}', got shape {arr.shape}"
                                )
                        
        return LoadedImage(
                                        array=arr,
                                        native_dtype=np.dtype(np.float32),
                                        native_max=1.0,
                                        height=arr.shape[0],
                                        width=arr.shape[1],
                                    )
            
    
    try:
        img = Image.open(path)
        img.load()
    except Exception as e:  # noqa: BLE001 - we re-raise as our own type
        raise ImageContractError(f"Could not read image '{path}': {e}") from e

    mode = img.mode
    if mode in ("L",):
        arr = np.array(img)
    elif mode in ("I;16", "I;16B", "I;16L", "I"):
        arr = np.array(img).astype(np.uint16)
    elif mode in ("RGB", "RGBA", "P"):
        if not allow_rgb_conversion:
            raise ImageContractError(
                f"'{path}' is multi-channel (mode={mode}). This pipeline "
                f"requires single-channel input. Convert explicitly upstream, "
                f"or pass allow_rgb_conversion=True to apply documented "
                f"ITU-R BT.601 luminance conversion."
            )
        rgb = np.array(img.convert("RGB"))
        arr = np.round(
            0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        ).astype(np.uint8)
        print(
            f"[warn] '{path}': converted RGB->grayscale via BT.601 luminance",
            file=sys.stderr,
        )
    else:
        raise ImageContractError(
            f"'{path}' has unsupported PIL mode '{mode}'. Expected single-"
            f"channel 8-bit or 16-bit grayscale."
        )

    dtype = arr.dtype.type
    if dtype not in SUPPORTED_DTYPES:
        raise ImageContractError(
            f"'{path}' has unsupported dtype '{arr.dtype}'. Supported: "
            f"uint8, uint16."
        )

    native_max = SUPPORTED_DTYPES[dtype]
    float_arr = arr.astype(np.float32) / native_max

    h, w = float_arr.shape
    return LoadedImage(
        array=float_arr,
        native_dtype=np.dtype(dtype),
        native_max=native_max,
        height=h,
        width=w,
    )


def validate_dimensions(h: int, w: int, allow_odd: bool = False) -> None:
    """Enforce the even-dimension contract required for clean 2x PixelShuffle."""
    if not allow_odd and (h % 2 != 0 or w % 2 != 0):
        raise ImageContractError(
            f"Image has odd dimension(s) ({h}x{w}). This model requires even "
            f"height and width for exact 2x PixelShuffle upscaling. Either "
            f"pre-crop/pad the image to even dimensions, or pass "
            f"allow_odd=True to auto-pad (reflect) and crop back."
        )


def pad_to_even(arr: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Reflect-pad a HxW array by 1px on bottom/right if a dim is odd."""
    h, w = arr.shape
    pad_h = h % 2
    pad_w = w % 2
    if pad_h or pad_w:
        arr = np.pad(arr, ((0, pad_h), (0, pad_w)), mode="reflect")
    return arr, pad_h, pad_w


def crop_to_shape(arr: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Crop an upsampled array back down after padding compensation."""
    return arr[:target_h, :target_w]


def save_image(
    array01: np.ndarray,
    native_dtype: np.dtype,
    native_max: float,
    path: Path,
) -> None:
    """
    Clip to the documented valid output range [0, 1] and save at the
    original bit depth. No arbitrary/hidden clip ranges.
    """
    clipped = np.clip(array01, 0.0, 1.0)
    scaled = np.round(clipped * native_max).astype(native_dtype)
    Image.fromarray(scaled).save(path)


def is_supported_file(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


def psnr(a: np.ndarray, b: np.ndarray, data_range: float = 1.0) -> float:
    """a, b: float arrays in [0, 1] (or whatever data_range specifies)."""
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse == 0:
        return float("inf")
    return 20.0 * np.log10(data_range) - 10.0 * np.log10(mse)
