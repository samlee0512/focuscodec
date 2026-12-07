import pytest

from focuscodec.video_io import y4m_info


@pytest.mark.parametrize("header, expected", [
    (b"YUV4MPEG2 W1280 H720 F60:1 Ip A0:0 C420jpeg XYSCSS=420JPEG\n", (1280, 720, 60.0)),
    (b"YUV4MPEG2 W352 H288 F30000:1001 Ip A128:117\n", (352, 288, 30000 / 1001)),
])
def test_y4m_info(tmp_path, header, expected):
    p = tmp_path / "clip.y4m"
    p.write_bytes(header + b"FRAME\n")
    assert y4m_info(p) == pytest.approx(expected)
