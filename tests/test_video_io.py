import shutil
import subprocess

import numpy as np
import pytest

from focuscodec.video_io import vmaf, write_yuv, y4m_info


@pytest.mark.parametrize("header, expected", [
    (b"YUV4MPEG2 W1280 H720 F60:1 Ip A0:0 C420jpeg XYSCSS=420JPEG\n", (1280, 720, 60.0)),
    (b"YUV4MPEG2 W352 H288 F30000:1001 Ip A128:117\n", (352, 288, 30000 / 1001)),
])
def test_y4m_info(tmp_path, header, expected):
    p = tmp_path / "clip.y4m"
    p.write_bytes(header + b"FRAME\n")
    assert y4m_info(p) == pytest.approx(expected)


def has_libvmaf() -> bool:
    """True if FFmpeg is installed and built with the libvmaf filter."""
    if shutil.which("ffmpeg") is None:
        return False
    result = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True)
    return "libvmaf" in result.stdout


@pytest.mark.skipif(not has_libvmaf(), reason="needs FFmpeg with libvmaf")
def test_vmaf_identical_beats_noisy(tmp_path):
    # 4 frames of a smooth left-to-right ramp, 128x96
    ramp = np.linspace(0, 255, 128, dtype=np.uint8)
    clean = np.tile(ramp, (4, 96, 1))

    rng = np.random.default_rng(0)
    noise = rng.normal(0, 25, clean.shape)
    noisy = np.clip(clean + noise, 0, 255).astype(np.uint8)

    ref_path = tmp_path / "ref.yuv"
    noisy_path = tmp_path / "noisy.yuv"
    write_yuv(ref_path, clean)
    write_yuv(noisy_path, noisy)

    same = vmaf(ref_path, ref_path, 128, 96)
    worse = vmaf(ref_path, noisy_path, 128, 96)
    assert same > 95
    assert worse < same - 10
