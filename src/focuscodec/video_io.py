"""Raw YUV 4:2:0 (8-bit) file I/O and FFmpeg/Kvazaar wrappers."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np


def frame_size(width: int, height: int) -> int:
    """Bytes in one yuv420p frame."""
    luma_bytes = width * height       # Y: one byte per pixel
    chroma_bytes = luma_bytes // 2    # U and V: a quarter of Y each
    return luma_bytes + chroma_bytes


def y4m_info(path: str | Path) -> tuple[int, int, float]:
    """(width, height, fps) from a .y4m header line."""
    with open(path, "rb") as f:
        header = f.readline()  # e.g. b"YUV4MPEG2 W1280 H720 F60:1 Ip ..."

    tags = {}
    for field in header.split()[1:]:  # [1:] skips the "YUV4MPEG2" signature
        letter = field[:1]            # b"W"
        value = field[1:]             # b"1280"
        tags[letter] = value

    width = int(tags[b"W"])
    height = int(tags[b"H"])
    num, den = tags[b"F"].split(b":")  # frame rate as a fraction, e.g. 30000:1001
    fps = int(num) / int(den)
    return width, height, fps


def y4m_to_yuv(src: str | Path, out: str | Path, frames: int | None = None) -> None:
    """Convert a .y4m clip (optionally only its first `frames` frames) to raw yuv420p."""
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src)]
    if frames:
        cmd += ["-frames:v", str(frames)]
    cmd += ["-f", "rawvideo", "-pix_fmt", "yuv420p", str(out)]
    subprocess.run(cmd, check=True)


def read_rgb(path: str | Path, width: int, height: int) -> np.ndarray:
    """All frames of a raw yuv420p file as (N, H, W, 3) uint8 RGB.

    shortcut: holds every frame in memory (~2.8 MB per 720p frame); stream in chunks for full-length clips.
    """
    cmd = [
        "ffmpeg", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{width}x{height}", "-i", str(path),  # input
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",  # output: RGB bytes to stdout
    ]
    result = subprocess.run(cmd, check=True, capture_output=True)
    pixels = np.frombuffer(result.stdout, dtype=np.uint8)
    return pixels.reshape(-1, height, width, 3)  # -1: numpy works out the number of frames


def read_luma(path: str | Path, width: int, height: int) -> np.ndarray:
    """All Y planes of a yuv420p file as (N, H, W) uint8."""
    raw = np.fromfile(path, dtype=np.uint8)
    bytes_per_frame = frame_size(width, height)
    n = raw.size // bytes_per_frame
    frames = raw[: n * bytes_per_frame].reshape(n, bytes_per_frame)  # one row per frame
    luma = frames[:, : width * height]  # Y comes first in each frame; drop U and V
    return luma.reshape(n, height, width)


def write_yuv(path: str | Path, luma: np.ndarray) -> None:
    """Write (N, H, W) luma frames as yuv420p with neutral (128) chroma."""
    n, h, w = luma.shape
    y_planes = luma.reshape(n, h * w).astype(np.uint8)
    chroma = np.full((n, h * w // 2), 128, dtype=np.uint8)  # U and V, flat grey
    frames = np.concatenate([y_planes, chroma], axis=1)    # each row: Y, then U and V
    frames.tofile(path)


def kvazaar_encode(src: Path, out: Path, width: int, height: int, qp: int, fps: int = 30,
                   roi: Path | None = None, preset: str = "medium", frames: int | None = None) -> int:
    """Encode raw yuv420p with constant QP; returns the bitstream size in bytes."""
    cmd = [
        "kvazaar",
        "-i", str(src),
        "--input-res", f"{width}x{height}",
        "--input-fps", str(fps),
        "--qp", str(qp),
        "--preset", preset,
        # low-delay GOP: Kvazaar reads --roi maps in coding order, so frames must not be reordered
        "--gop", "lp-g4d3t1",
        "-o", str(out),
    ]
    if frames:
        cmd += ["-n", str(frames)]
    if roi:
        cmd += ["--roi", str(roi)]
    subprocess.run(cmd, check=True, capture_output=True)
    return out.stat().st_size


def vmaf(ref: str | Path, dist: str | Path, width: int, height: int) -> float:
    """Pooled VMAF (FFmpeg libvmaf, default model) of a decoded yuv420p clip against its source."""
    # Raw yuv has no header, so FFmpeg must be told the format and size of each input.
    raw_input = ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{width}x{height}"]
    cmd = [
        "ffmpeg", "-hide_banner", "-nostats",
        *raw_input, "-i", str(dist),  # input 0: the decoded clip (libvmaf wants the distorted one first)
        *raw_input, "-i", str(ref),   # input 1: the source clip
        "-lavfi", "[0:v][1:v]libvmaf=n_threads=8",
        "-f", "null", "-",            # no output file; we only need the score
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    log = result.stderr  # FFmpeg prints the score to stderr, e.g. "VMAF score: 79.76"

    match = re.search(r"VMAF score: ([\d.]+)", log)
    if match is None:
        raise RuntimeError("no VMAF score in the FFmpeg output (is FFmpeg built with libvmaf?)")
    return float(match.group(1))


def decode_to_yuv(bitstream: Path, out: Path) -> None:
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(bitstream),
        "-f", "rawvideo", "-pix_fmt", "yuv420p", str(out),
    ]
    subprocess.run(cmd, check=True)
