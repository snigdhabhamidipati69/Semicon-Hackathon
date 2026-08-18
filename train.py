"""
train.py — trains DenoiseSRNet and exports model.pt with embedded config.

Usage:
    python train.py --lr_dir ./data/train_lr --hr_dir ./data/train_hr \
        --out model.pt --epochs 50 --batch_size 16

Notes:
  * Validation PSNR/SSIM is tracked, but so is a defect-preservation proxy
    (mean gradient-magnitude ratio between pred and target on high-gradient
    regions) — a model that erases weak anomalies will show reconstruction
    metrics improving while this ratio drops, which is exactly the failure
    mode Phase 3 asks us to catch. This is a coarse proxy, not a substitute
    for the manual defect-preservation review called for in the spec.
  * Checkpointing saves the best model by validation SSIM (ties broken by
    PSNR), not just training loss.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import PairedDenoiseSRDataset, discover_pairs, group_split, validate_pair_dimensions
from losses import CombinedLoss, SobelGradientLoss
from model import DEFAULT_CONFIG, build_model
from utils import psnr


def parse_args():
    p = argparse.ArgumentParser(description="Train blind denoise + 2x SR model")
    p.add_argument("--lr_dir", type=Path, required=True)
    p.add_argument("--hr_dir", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("model.pt"))
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--crop_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--val_fraction", type=float, default=0.15)
    p.add_argument("--num_blocks", type=int, default=12)
    p.add_argument("--base_channels", type=int, default=64)
    p.add_argument("--use_attention", action="store_true")
    p.add_argument("--ssim_weight", type=float, default=0.2)
    p.add_argument("--grad_weight", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_extra_degradation", action="store_true")
    p.add_argument(
        "--skip_pair_validation",
        action="store_true",
        help="Skip the (slow but recommended) full pair dimension/dtype check.",
    )
    return p.parse_args()


def defect_preservation_ratio(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    Coarse proxy metric: ratio of gradient-magnitude energy in pred vs
    target, restricted to pixels where the target already has strong local
    gradients (candidate defect/edge pixels). Ratio << 1 suggests the model
    is smoothing away real structure; ratio >> 1 suggests it's inventing
    structure. Neither is fine; report distance from 1.0.
    """
    sobel = SobelGradientLoss().to(pred.device)
    with torch.no_grad():
        pred_grad = sobel._gradient_mag(pred)
        target_grad = sobel._gradient_mag(target)
        mask = target_grad > target_grad.mean() + target_grad.std()
        if mask.sum() == 0:
            return 1.0
        ratio = (pred_grad[mask].mean() / (target_grad[mask].mean() + 1e-8)).item()
    return ratio


def evaluate(model, loader, device) -> dict:
    model.eval()
    total_psnr, total_ssim_loss, total_defect_ratio, n = 0.0, 0.0, 0.0, 0
    ssim_loss_fn = CombinedLoss().ssim.to(device)
    with torch.inference_mode():
        for lr, hr in loader:
            lr, hr = lr.to(device), hr.to(device)
            pred = model(lr)
            pred_c = torch.clamp(pred, 0.0, 1.0)
            for i in range(pred_c.shape[0]):
                total_psnr += psnr(
                    pred_c[i, 0].cpu().numpy(), hr[i, 0].cpu().numpy()
                )
                n += 1
            total_ssim_loss += ssim_loss_fn(pred_c, hr).item() * pred_c.shape[0]
            total_defect_ratio += defect_preservation_ratio(pred_c, hr) * pred_c.shape[0]
    return {
        "val_psnr": total_psnr / max(n, 1),
        "val_ssim": 1.0 - total_ssim_loss / max(n, 1),
        "val_defect_ratio": total_defect_ratio / max(n, 1),
    }


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] device: {device}")

    torch.manual_seed(args.seed)

    print("[train] discovering and validating LR/HR pairs...")
    records = discover_pairs(args.lr_dir, args.hr_dir)
    print(f"[train] found {len(records)} pairs")

    if not args.skip_pair_validation:
        problems = validate_pair_dimensions(records)
        if problems:
            print(f"[train] ABORTING: {len(problems)} pair validation problems found:")
            for p in problems[:20]:
                print(f"  - {p}")
            if len(problems) > 20:
                print(f"  ... and {len(problems) - 20} more")
            raise SystemExit(1)

    train_records, val_records = group_split(
        records, val_fraction=args.val_fraction, seed=args.seed
    )
    train_groups = sorted({r.group for r in train_records})
    val_groups = sorted({r.group for r in val_records})
    overlap = set(train_groups) & set(val_groups)
    assert not overlap, f"Leakage detected! Groups in both splits: {overlap}"
    print(
        f"[train] split: {len(train_records)} train pairs "
        f"({len(train_groups)} groups), {len(val_records)} val pairs "
        f"({len(val_groups)} groups)"
    )

    train_ds = PairedDenoiseSRDataset(
        train_records,
        crop_size=args.crop_size,
        train=True,
        extra_degradation=not args.no_extra_degradation,
        seed=args.seed,
    )
    val_ds = PairedDenoiseSRDataset(val_records, crop_size=None, train=False)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, drop_last=True
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2)

    config = dict(DEFAULT_CONFIG)
    config.update(
        {
            "num_blocks": args.num_blocks,
            "base_channels": args.base_channels,
            "use_attention": args.use_attention,
        }
    )
    model = build_model(config).to(device)
    print(f"[train] model params: {model.count_parameters():,}")

    criterion = CombinedLoss(
        ssim_weight=args.ssim_weight, grad_weight=args.grad_weight
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )

    best_ssim = -1.0
    best_psnr = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running = {"total": 0.0, "recon": 0.0, "ssim": 0.0, "grad": 0.0}
        n_batches = 0

        for lr, hr in train_loader:
            lr, hr = lr.to(device), hr.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(lr)
            losses = criterion(pred, hr)
            losses["total"].backward()
            optimizer.step()

            for k in running:
                running[k] += losses[k].item()
            n_batches += 1

        scheduler.step()
        train_metrics = {k: v / max(n_batches, 1) for k, v in running.items()}
        val_metrics = evaluate(model, val_loader, device)
        dt = time.time() - t0

        print(
            f"[epoch {epoch:03d}/{args.epochs}] "
            f"train_loss={train_metrics['total']:.4f} "
            f"val_psnr={val_metrics['val_psnr']:.2f} "
            f"val_ssim={val_metrics['val_ssim']:.4f} "
            f"defect_ratio={val_metrics['val_defect_ratio']:.3f} "
            f"({dt:.1f}s)"
        )
        history.append({"epoch": epoch, **train_metrics, **val_metrics})

        is_best = val_metrics["val_ssim"] > best_ssim or (
            val_metrics["val_ssim"] == best_ssim and val_metrics["val_psnr"] > best_psnr
        )
        if is_best:
            best_ssim = val_metrics["val_ssim"]
            best_psnr = val_metrics["val_psnr"]
            save_checkpoint(model, config, args, args.out, history)
            print(f"  -> new best (val_ssim={best_ssim:.4f}), saved to {args.out}")

    print(f"[train] done. best val_ssim={best_ssim:.4f}, val_psnr={best_psnr:.2f}")
    print(
        "[train] NOTE: defect_ratio in the log above is a coarse automated "
        "proxy only. Per Phase 3, manually review tiny particles, weak "
        "contrast anomalies, and 1-2px line gaps/bridges before shipping."
    )


def save_checkpoint(model, config, args, out_path: Path, history: list[dict]):
    train_args = {
        k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
    }
    payload = {
        "state_dict": model.state_dict(),
        "config": config,
        "train_args": train_args,
        "history": history,
    }
    torch.save(payload, out_path)
    # Also write a human-readable sidecar with the config/history for
    # anyone auditing the model without loading it in torch.
    sidecar = out_path.with_suffix(".json")
    with open(sidecar, "w") as f:
        json.dump(
            {"config": config, "history": history},
            f,
            indent=2,
            default=str,
        )


if __name__ == "__main__":
    main()
