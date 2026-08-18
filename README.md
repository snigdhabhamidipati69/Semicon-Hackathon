# Team Name — Blind Microscopy Denoising + 2x Super-Resolution

## What this does
Reads single-channel microscopy images from `<input-dir>` (as `.npy` files),
denoises and upscales each one 2x, and writes the restored array to
`<output-dir>` under the same filename.

## Setup
```bash
pip install -r requirements.txt
```
No internet access is required at run time — model weights are bundled in
`models/model.pt` and loaded directly from disk. No API keys, no additional
downloads, no manual configuration.

GPU is used automatically if available (`torch.cuda.is_available()`);
otherwise falls back to CPU with no flag or config change needed.

## Run
```bash
python run.py <input-dir> <output-dir>
```
Example:
```bash
python run.py /data/test_noisy /data/test_restored
```

## Contract
- Reads every `.npy` file in `<input-dir>` (non-recursive).
- Creates `<output-dir>` automatically if it doesn't exist.
- Writes exactly one restored `.npy` per input file, same filename.
- Accepts single-channel input as 2D `(H, W)`, or 3D `(H, W, 1)` /
  `(1, H, W)`. Output shape mirrors the input's style: 2D input -> 2D
  output `(2H, 2W)`; `(H, W, 1)` input -> `(2H, 2W, 1)` output.
- Accepts integer (uint8/uint16, auto-normalized) or float
  (assumed pre-normalized to `[0, 1]`, tolerance +/-0.02) input arrays.
- Output values are guaranteed in `[0, 1]`: any NaN/Inf in the input is
  swept to a safe value before inference, and output is clipped after.
- Odd input dimensions are handled automatically (reflect-pad to even
  before inference, cropped back to `2x` the original size after) — no
  odd-size input is rejected.
- One bad/corrupt input file is reported and skipped, not fatal to the
  whole batch; the process exits non-zero only if at least one file
  failed, so a fully successful run always exits 0.

## Files
- `run.py` — entry point, exact CLI contract above.
- `model.py` — model architecture (residual CNN + PixelShuffle, 2x).
- `models/model.pt` — trained weights + embedded architecture config.
- `requirements.txt` — pinned dependencies.

## Architecture (brief)
Residual CNN with a global bilinear-upsample skip connection (the network
predicts a correction on top of a safe interpolation rather than
reconstructing from scratch, so it doesn't hallucinate structure not
present in the input) and a PixelShuffle x2 reconstruction head. Trained
with Charbonnier + SSIM + a small-weight Sobel gradient loss — no GAN,
diffusion, or perceptual loss, since those can invent plausible-looking
fine structure that was never in the original noisy image, which is
undesirable for defect-preservation in inspection imagery.

## Notes / assumptions to verify against the grader's actual data
- Float `.npy` inputs are assumed already normalized to `[0, 1]`. If the
  grader's arrays use a different float convention, this will reject them
  with a clear "values range [...] out of [0,1]" error rather than silently
  misinterpreting the data — check `run.py`'s `load_npy_array` if that
  happens.
- Target resolution is exactly 2x input in both dimensions
  (`TARGET_SCALE = 2` at the top of `run.py`). Adjust if the grader expects
  a different fixed output resolution.
