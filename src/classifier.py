"""px/mm calibration, colour-based denomination and EGP total."""

from typing import NamedTuple

VALUES_EGP = {"25 PT": 0.25, "50 PT": 0.50, "1 EGP": 1.00}
# Hue is OpenCV's 0-180 scale. Tuned on the 13 labelled Roboflow photos (same camera);
# retune on new photos. Size is not used: it changes with photo distance and stretch.
# shortcut: a silver coin with a copper-looking hue (or a faint bimetal seam) is misread.
BIMETAL_HUE_GAP = 12  # core and ring hues differ by more than this: 1 EGP
SILVER_MIN_HUE = 94  # whole-coin hue at or above this is silver (25 PT), below is copper (50 PT)


class Coin(NamedTuple):
    x: int
    y: int
    r: int
    diameter_mm: float
    label: str
    value_egp: float


def calibrate(circles, ref_mm=25.0, px_per_mm=None):
    """Pixels per mm: the manual ratio if given, else the largest coin is ref_mm wide."""
    if px_per_mm is None:
        if ref_mm <= 0:
            raise ValueError("ref_mm must be positive")
        return 2 * max(c.r for c in circles) / ref_mm
    if px_per_mm <= 0:
        raise ValueError("px_per_mm must be positive")
    return px_per_mm


def hue_gap(circle):
    """Circular distance between core and ring hue (hue wraps at 180)."""
    d = abs(circle.inner_hsv[0] - circle.outer_hsv[0]) % 180
    return min(d, 180 - d)


def label_coin(circle):
    if hue_gap(circle) > BIMETAL_HUE_GAP:
        return "1 EGP"
    return "25 PT" if circle.outer_hsv[0] >= SILVER_MIN_HUE else "50 PT"


def classify(circles, ref_mm=25.0, px_per_mm=None):
    """Return (coins, total_egp, scale); scale is None when there is nothing to scale."""
    if not circles:
        return [], 0.0, px_per_mm
    scale = calibrate(circles, ref_mm, px_per_mm)
    coins = []
    for c in circles:
        label = label_coin(c)
        coins.append(Coin(c.x, c.y, c.r, 2 * c.r / scale, label, VALUES_EGP[label]))
    return coins, sum(c.value_egp for c in coins), scale
