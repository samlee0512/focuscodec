"""W1 smoke test: does Kvazaar apply a *different* ROI map to each frame, with the expected sign?

Synthetic video of independent textured frames (so inter prediction can't carry quality over).
ROI maps alternate per frame: even frames favour the LEFT half (-D left, +D right),
odd frames favour the RIGHT half. If per-frame ROI works, (PSNR_left - PSNR_right)
must be positive on even frames and negative on odd frames. A no-ROI encode should show ~0 gap.

Usage: python scripts/smoke_test_roi.py   (needs kvazaar + ffmpeg on PATH)
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

from focuscodec.metrics import psnr
from focuscodec.roi_map import delta_qp, grid_shape, write_roi_file
from focuscodec.video_io import decode_to_yuv, kvazaar_encode, read_luma, write_yuv

W, H, N, QP, D = 640, 384, 16, 32, 10


def textured_frames(rng: np.random.Generator) -> np.ndarray:
    """Smoothed noise: real texture for the encoder to spend bits on."""
    kernel = np.ones(5) / 5  # 5-pixel moving average

    def blur(line):
        return np.convolve(line, kernel, "same")

    noise = rng.normal(0, 1, (N, H // 4, W // 4))
    texture = np.kron(noise, np.ones((4, 4)))        # blow each noise value up to a 4x4 patch
    texture = np.apply_along_axis(blur, 2, texture)  # blur along each row
    texture = np.apply_along_axis(blur, 1, texture)  # blur along each column
    pixels = 128 + 40 * texture                      # mid-grey with some contrast
    return np.clip(pixels, 0, 255).astype(np.uint8)


def side_gaps(ref: np.ndarray, dec: np.ndarray) -> list[float]:
    """Per frame: PSNR of the left half minus PSNR of the right half."""
    left = np.zeros((H, W), bool)
    left[:, : W // 2] = True
    gaps = []
    for ref_frame, dec_frame in zip(ref, dec):
        left_psnr = psnr(ref_frame, dec_frame, left)
        right_psnr = psnr(ref_frame, dec_frame, ~left)
        gaps.append(left_psnr - right_psnr)
    return gaps


def main() -> int:
    rng = np.random.default_rng(0)
    ref = textured_frames(rng)

    rows, cols = grid_shape(W, H)
    left_cols = np.arange(cols) < cols // 2  # True for the CTU columns in the left half
    maps = []
    for i in range(N):
        if i % 2 == 0:
            favoured = left_cols
        else:
            favoured = ~left_cols
        roi = np.broadcast_to(favoured, (rows, cols))  # same columns on every row
        maps.append(delta_qp(roi, D))

    sizes = {}
    gaps = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = tmp / "src.yuv"
        roi_file = tmp / "roi.bin"
        write_yuv(src, ref)
        write_roi_file(roi_file, maps)

        for name, roi in [("no_roi", None), ("roi", roi_file)]:
            hevc = tmp / f"{name}.hevc"
            dec = tmp / f"{name}.yuv"
            sizes[name] = kvazaar_encode(src, hevc, W, H, QP, roi=roi, frames=N)
            decode_to_yuv(hevc, dec)
            gaps[name] = side_gaps(ref, read_luma(dec, W, H))

    print(f"{'frame':>5} {'expected':>9} {'no_roi gap':>11} {'roi gap':>9}")
    ok = True
    for i in range(N):
        no_roi_gap = gaps["no_roi"][i]
        roi_gap = gaps["roi"][i]
        if i % 2 == 0:
            expected = "+"
            good = roi_gap > 1.0
        else:
            expected = "-"
            good = roi_gap < -1.0
        if not good:
            ok = False
        flag = "" if good else "  <-- FAIL"
        print(f"{i:>5} {expected:>9} {no_roi_gap:>11.2f} {roi_gap:>9.2f} {flag}")

    print(f"bytes: no_roi={sizes['no_roi']}  roi={sizes['roi']}")
    if ok:
        print("PASS: per-frame ROI and sign convention confirmed")
        return 0
    print("FAIL: see plan's fallback (FFmpeg addroi + x265, then background blur)")
    return 1


if __name__ == "__main__":
    sys.exit(main())
