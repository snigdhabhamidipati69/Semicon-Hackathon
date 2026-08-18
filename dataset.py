"""
dataset.py — paired LR/HR dataset with leakage-safe splitting.

Key contract decisions:
  * Splitting is done by *source group* (e.g. wafer ID or source image
    stem), never by random patch, and never by random whole-image when
    multiple images share a source. This file provides a pluggable
    `group_key_fn` so callers can define what a "source" is for their
    dataset (default: filename stem before the first underscore).
  * Pair alignment is checked by matching filenames between the LR and HR
    directories, and dimension ratio is checked (HR must be exactly 2x LR
    in both dimensions). Mismatches are reported, not silently skipped.
  * Degradation augmentation (extra synthetic noise on top of whatever the
    LR images already contain) is applied only to the *training* split, and
    strengths/distributions are varied per-sample so the model doesn't
    overfit to one noise profile.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from utils import (
    ImageContractError,
    is_supported_file,
    load_image,
    validate_dimensions,
)


def default_group_key_fn(filename_stem: str) -> str:
    """
    Default source-group extraction: everything before the first
    underscore, e.g. 'wafer03_region1_002' -> 'wafer03'.
    Override with a custom group_key_fn if your naming differs.
    """
    return filename_stem.split("_")[0]


@dataclass
class PairRecord:
    lr_path: Path
    hr_path: Path
    group: str


def discover_pairs(
    lr_dir: Path,
    hr_dir: Path,
    group_key_fn: Callable[[str], str] = default_group_key_fn,
) -> list[PairRecord]:
    """
    Match LR/HR files by filename stem. Reports (raises) on:
      - files present in one dir but not the other
      - unsupported extensions
    """
    lr_files = {p.stem: p for p in lr_dir.iterdir() if is_supported_file(p)}
    hr_files = {p.stem: p for p in hr_dir.iterdir() if is_supported_file(p)}

    lr_only = sorted(set(lr_files) - set(hr_files))
    hr_only = sorted(set(hr_files) - set(lr_files))
    if lr_only or hr_only:
        raise ImageContractError(
            f"LR/HR directories are not aligned.\n"
            f"  In LR but missing from HR ({len(lr_only)}): {lr_only[:10]}"
            f"{'...' if len(lr_only) > 10 else ''}\n"
            f"  In HR but missing from LR ({len(hr_only)}): {hr_only[:10]}"
            f"{'...' if len(hr_only) > 10 else ''}"
        )

    records = []
    for stem in sorted(lr_files):
        records.append(
            PairRecord(
                lr_path=lr_files[stem],
                hr_path=hr_files[stem],
                group=group_key_fn(stem),
            )
        )
    return records


def validate_pair_dimensions(records: list[PairRecord], scale: int = 2) -> list[str]:
    """
    Returns a list of human-readable problem descriptions (empty if all
    pairs are valid). Does not raise, so caller can decide whether to
    reject individual pairs or abort the whole run.
    """
    problems = []
    for rec in records:
        try:
                lr = load_image(rec.lr_path)
                hr = load_image(rec.hr_path)
        except ImageContractError as e:
            problems.append(str(e))
            continue

        validate_dimensions(lr.height, lr.width)
        exp_h, exp_w = lr.height * scale, lr.width * scale
        if hr.height != exp_h or hr.width != exp_w:
            problems.append(
                f"{rec.lr_path.name}: LR is {lr.height}x{lr.width}, expected "
                f"HR {exp_h}x{exp_w}, got {hr.height}x{hr.width}"
            )
        if lr.native_dtype != hr.native_dtype:
            problems.append(
                f"{rec.lr_path.name}: LR dtype {lr.native_dtype} != HR dtype "
                f"{hr.native_dtype}"
            )
    return problems


def group_split(
    records: list[PairRecord],
    val_fraction: float = 0.15,
    seed: int = 42,
) -> tuple[list[PairRecord], list[PairRecord]]:
    """
    Split by source group so no wafer/source appears in both train and val.
    """
    groups: dict[str, list[PairRecord]] = defaultdict(list)
    for r in records:
        groups[r.group].append(r)

    group_names = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_names)

    n_val_groups = max(1, round(len(group_names) * val_fraction))
    val_groups = set(group_names[:n_val_groups])

    train_records = [r for r in records if r.group not in val_groups]
    val_records = [r for r in records if r.group in val_groups]
    return train_records, val_records


def add_synthetic_degradation(
    img01: np.ndarray,
    rng: np.random.Generator,
    speckle_strength_range: tuple[float, float] = (0.0, 0.15),
    gaussian_std_range: tuple[float, float] = (0.0, 0.05),
) -> np.ndarray:
    """
    Adds extra mixed multiplicative speckle + additive Gaussian noise on
    top of an already-loaded [0,1] image, with per-sample randomized
    strength. Used only on the training split to broaden the noise
    distribution the model sees (per Phase 2: "including distributions
    different from training defaults" should be swept during Phase 3 OOD
    testing, not baked in as a fixed constant here).
    """
    speckle_strength = rng.uniform(*speckle_strength_range)
    gaussian_std = rng.uniform(*gaussian_std_range)

    speckle = 1.0 + rng.normal(0.0, speckle_strength, size=img01.shape)
    out = img01 * speckle

    gaussian = rng.normal(0.0, gaussian_std, size=img01.shape)
    out = out + gaussian

    return np.clip(out, 0.0, 1.0).astype(np.float32)


class PairedDenoiseSRDataset(Dataset):
    """
    Yields (lr_tensor, hr_tensor) pairs, both float32 in [0, 1], shaped
    (1, H, W) and (1, 2H, 2W).

    Augmentation (train split only): random crop, horizontal/vertical flip,
    90-degree rotation, and synthetic degradation strengthening. Crops are
    taken from full images that were already assigned to train/val by
    group_split — cropping does NOT create new leakage because a given
    image's crops never span the train/val boundary (the whole image is on
    one side already).
    """

    def __init__(
        self,
        records: list[PairRecord],
        crop_size: Optional[int] = 128,
        train: bool = True,
        extra_degradation: bool = True,
        seed: int = 0,
    ):
        self.records = records
        self.crop_size = crop_size
        self.train = train
        self.extra_degradation = extra_degradation
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.records)

    def _random_crop(self, lr: np.ndarray, hr: np.ndarray):
        cs = self.crop_size
        h, w = lr.shape
        if h < cs or w < cs:
            raise ImageContractError(
                f"Image smaller than crop_size ({h}x{w} < {cs}x{cs})"
            )
        top = self.rng.integers(0, h - cs + 1)
        left = self.rng.integers(0, w - cs + 1)
        lr_crop = lr[top: top + cs, left: left + cs]
        hr_crop = hr[top * 2: (top + cs) * 2, left * 2: (left + cs) * 2]
        return lr_crop, hr_crop

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        lr = load_image(rec.lr_path).array
        hr = load_image(rec.hr_path).array

        if self.train and self.crop_size is not None:
            lr, hr = self._random_crop(lr, hr)

        if self.train:
            if self.rng.random() < 0.5:
                lr, hr = np.fliplr(lr).copy(), np.fliplr(hr).copy()
            if self.rng.random() < 0.5:
                lr, hr = np.flipud(lr).copy(), np.flipud(hr).copy()
            k = int(self.rng.integers(0, 4))
            if k:
                lr, hr = np.rot90(lr, k).copy(), np.rot90(hr, k).copy()

            if self.extra_degradation:
                lr = add_synthetic_degradation(lr, self.rng)

        lr_t = torch.from_numpy(lr).unsqueeze(0).float()
        hr_t = torch.from_numpy(hr).unsqueeze(0).float()
        return lr_t, hr_t
