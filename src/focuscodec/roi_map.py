"""Turn person masks into per-frame delta-QP maps in Kvazaar's --roi format.

Kvazaar binary ROI format (one block per frame, repeated):
    int32 width, int32 height, then width*height int8 delta-QP values in raster order.
Negative delta-QP = finer quantization = higher quality.
Kvazaar consumes one map per frame in *coding* order, so encode with a low-delay GOP
(see video_io.kvazaar_encode) to keep map i on display frame i.
"""
from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np

CTU = 64  # HEVC coding tree unit size used by Kvazaar


def grid_shape(width: int, height: int, block: int = CTU) -> tuple[int, int]:
    """(rows, cols) of the block grid covering a width x height frame."""
    rows = math.ceil(height / block)
    cols = math.ceil(width / block)
    return rows, cols


def mask_to_grid(mask: np.ndarray, block: int = CTU) -> np.ndarray:
    """Fraction of ROI pixels in each block. mask: (H, W) bool or [0, 1] float."""
    height, width = mask.shape
    rows, cols = grid_shape(width, height, block)

    # Pad the mask with zeros so every block is a full block x block square.
    padded = np.zeros((rows * block, cols * block), dtype=np.float32)
    padded[:height, :width] = mask

    # Mark the real (not padded) pixels, so edge blocks are averaged over real pixels only.
    inside = np.zeros_like(padded)
    inside[:height, :width] = 1.0

    # Reshape to (rows, block, cols, block): axes 1 and 3 hold the pixels of one block.
    person_pixels = padded.reshape(rows, block, cols, block).sum(axis=(1, 3))
    real_pixels = inside.reshape(rows, block, cols, block).sum(axis=(1, 3))
    return person_pixels / real_pixels


def dilate(grid: np.ndarray, steps: int = 1) -> np.ndarray:
    """Grow a boolean block grid by `steps` blocks: a block turns on if any of its 8 neighbours is on."""
    rows, cols = grid.shape
    out = grid.astype(bool)
    for _ in range(steps):
        padded = np.pad(out, 1)  # one ring of False around the grid
        grown = np.zeros_like(out)
        # Slide a rows x cols window to each of the 9 offsets of a 3x3 neighbourhood and OR them.
        for dy in range(3):
            for dx in range(3):
                shifted = padded[dy:dy + rows, dx:dx + cols]
                grown = grown | shifted
        out = grown
    return out


class TemporalSmoother:
    """Exponential moving average + hysteresis, so blocks don't flicker in/out of the ROI."""

    def __init__(self, alpha: float = 0.6, on: float = 0.5, off: float = 0.3):
        self.alpha = alpha  # weight of the newest frame in the average
        self.on = on        # an OFF block switches on at this average coverage
        self.off = off      # an ON block switches off below this average coverage
        self.avg: np.ndarray | None = None
        self.state: np.ndarray | None = None

    def __call__(self, coverage: np.ndarray) -> np.ndarray:
        if self.avg is None:
            # First frame: there is no history yet, so the average is this frame.
            self.avg = coverage.astype(np.float32)
            self.state = self.avg >= self.on
        else:
            self.avg = self.alpha * coverage + (1 - self.alpha) * self.avg
            stay_on = self.avg >= self.off   # rule for blocks that are ON now
            turn_on = self.avg >= self.on    # rule for blocks that are OFF now
            self.state = np.where(self.state, stay_on, turn_on)
        return self.state.copy()


def delta_qp(roi: np.ndarray, d: int) -> np.ndarray:
    """-d inside the ROI, +d outside."""
    offsets = np.where(roi, -d, d)
    return offsets.astype(np.int8)


def roi_maps(masks, d: int, dilation: int = 1, smoother: TemporalSmoother | None = None) -> list[np.ndarray]:
    """Per-frame ΔQP maps from (N, H, W) person masks."""
    if smoother is None:
        smoother = TemporalSmoother()
    maps = []
    for mask in masks:
        coverage = mask_to_grid(mask)    # step 1: share of person pixels in each CTU
        roi = smoother(coverage)         # step 2: smooth over time -> True/False per CTU
        roi = dilate(roi, dilation)      # step 3: safety ring around the people
        qp_map = delta_qp(roi, d)        # step 4: -d on people, +d elsewhere
        maps.append(qp_map)
    return maps


def write_roi_file(path: str | Path, frames: list[np.ndarray]) -> None:
    with open(path, "wb") as f:
        for qp_map in frames:
            qp_map = qp_map.astype(np.int8)
            rows, cols = qp_map.shape
            header = struct.pack("<ii", cols, rows)  # two little-endian int32: width, height
            f.write(header)
            f.write(qp_map.tobytes())


def read_roi_file(path: str | Path) -> list[np.ndarray]:
    data = Path(path).read_bytes()
    frames = []
    pos = 0
    while pos < len(data):
        cols, rows = struct.unpack_from("<ii", data, pos)
        pos += 8  # the header is two 4-byte ints
        values = np.frombuffer(data, dtype=np.int8, count=rows * cols, offset=pos)
        frames.append(values.reshape(rows, cols).copy())
        pos += rows * cols
    return frames
