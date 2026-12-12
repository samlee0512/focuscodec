import pytest

from focuscodec.bdrate import bd_rate

RATES = [100, 200, 400, 800]
PSNRS = [30, 33, 36, 39]


def test_bd_rate_identical_is_zero():
    assert bd_rate(RATES, PSNRS, RATES, PSNRS) == pytest.approx(0, abs=1e-9)


def test_bd_rate_half_bits_is_minus_50():
    half_rates = []
    for rate in RATES:
        half_rates.append(rate / 2)
    assert bd_rate(RATES, PSNRS, half_rates, PSNRS) == pytest.approx(-50, abs=1e-6)
