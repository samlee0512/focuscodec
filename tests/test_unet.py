import pytest

torch = pytest.importorskip("torch")  # CI installs only the base package, without torch

from focuscodec.unet import UNet  # noqa: E402


def test_unet_output_matches_input_size():
    model = UNet(pretrained=False)
    model.eval()
    images = torch.zeros(2, 3, 100, 130)  # odd sizes, not multiples of 32
    with torch.inference_mode():
        logits = model(images)
    assert logits.shape == (2, 1, 100, 130)
