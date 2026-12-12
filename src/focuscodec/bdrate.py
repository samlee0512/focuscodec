"""Bjontegaard delta rate (BD-rate) with piecewise-cubic (PCHIP) interpolation.

BD-rate = average % bitrate change of the test codec vs the anchor at equal quality,
over the overlapping quality range. Negative = test needs fewer bits.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator


def _log_rate_integral(rate, quality, lo, hi):
    """Area under log(rate) as a function of quality, from quality lo to hi."""
    quality = np.asarray(quality, dtype=float)
    log_rate = np.log(np.asarray(rate, dtype=float))
    order = np.argsort(quality)  # the interpolator needs increasing x values
    curve = PchipInterpolator(quality[order], log_rate[order])
    return curve.integrate(lo, hi)


def bd_rate(anchor_rate, anchor_quality, test_rate, test_quality) -> float:
    # Compare only over the quality range both curves cover.
    lo = max(min(anchor_quality), min(test_quality))
    hi = min(max(anchor_quality), max(test_quality))
    if hi <= lo:
        raise ValueError("quality ranges do not overlap")

    anchor_area = _log_rate_integral(anchor_rate, anchor_quality, lo, hi)
    test_area = _log_rate_integral(test_rate, test_quality, lo, hi)

    # Average gap in log(rate) over the range, turned back into a % change in bitrate.
    mean_log_gap = (test_area - anchor_area) / (hi - lo)
    return float((np.exp(mean_log_gap) - 1) * 100)
