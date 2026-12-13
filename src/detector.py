"""Stateless preprocessing, coin outline detection (ellipses) and HSV sampling."""

from typing import NamedTuple

import cv2
import numpy as np

MAX_WIDTH = 1000
# Fractions of the coin's axes. The gap skips the bimetallic seam, the 0.90
# limit skips the rim shadow and background.
INNER_BAND = (0.0, 0.55)
OUTER_BAND = (0.60, 0.90)
# Canny edge thresholds: lower finds faint copper coins, but adds noise edges.
CANNY = (25, 80)
MIN_RADIUS, MAX_RADIUS = 20, 120  # px, at MAX_WIDTH scale
MIN_ASPECT = 0.6  # minor/major axis; stretched photos make coins oval
MAX_FILL_RATIO = 0.15  # contour area vs fitted ellipse area: rejects blobs and lines


class Ellipse(NamedTuple):
    x: int
    y: int
    a: float  # full major axis, px
    b: float  # full minor axis, px
    angle: float  # degrees
    inner_hsv: tuple  # median (H, S, V) of the core
    outer_hsv: tuple  # median (H, S, V) of the ring

    @property
    def r(self):
        """Radius of the circle with the same area: the size used for calibration."""
        return round(float(np.sqrt(self.a * self.b)) / 2)


def load_image(path):
    """Read a BGR image (imread applies EXIF rotation) and cap its width."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot read image: {path}")
    height, width = image.shape[:2]
    if width > MAX_WIDTH:
        size = (MAX_WIDTH, round(height * MAX_WIDTH / width))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return image


def preprocess(image):
    """Grayscale + Gaussian blur to suppress background grain and engravings."""
    return cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 1.5)


def find_ellipses(blurred):
    """Outlines that look like a coin: closed, round-ish, the right size.

    Returns (x, y, a, b, angle) tuples. Outer contours only, so the seam and
    engraving inside a bimetallic coin do not become coins of their own.
    """
    edges = cv2.Canny(blurred, *CANNY)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    found = []
    for contour in contours:
        if len(contour) < 20:  # fitEllipse needs at least 5 points; short ones are noise
            continue
        (x, y), (a, b), angle = cv2.fitEllipse(contour)
        if not (MIN_RADIUS <= min(a, b) / 2 and max(a, b) / 2 <= MAX_RADIUS):
            continue
        if min(a, b) / max(a, b) < MIN_ASPECT:
            continue
        fill = cv2.contourArea(contour) / (np.pi * a * b / 4)
        if abs(fill - 1) > MAX_FILL_RATIO:
            continue
        found.append((x, y, a, b, angle))
    return found


def equivalent_radius(shape):
    return float(np.sqrt(shape[2] * shape[3])) / 2


def remove_overlaps(shapes):
    """Drop duplicate/nested outlines: a center inside a larger outline is not a new coin."""
    kept = []
    for shape in sorted(shapes, key=equivalent_radius, reverse=True):
        x, y = shape[0], shape[1]
        if all(np.hypot(x - k[0], y - k[1]) >= equivalent_radius(k) for k in kept):
            kept.append(shape)
    return kept


def band_mask(shape_hw, shape, band):
    """Binary mask of the ring band[0]..band[1] of the ellipse, as fractions of its axes."""
    x, y, a, b, angle = shape
    mask = np.zeros(shape_hw, np.uint8)
    cv2.ellipse(mask, ((x, y), (a * band[1], b * band[1]), angle), 255, -1)
    if band[0] > 0:
        cv2.ellipse(mask, ((x, y), (a * band[0], b * band[0]), angle), 0, -1)
    return mask


def detect(image):
    """Return (coins, blurred, raw_shapes); the last two are for debug output."""
    blurred = preprocess(image)
    raw = remove_overlaps(find_ellipses(blurred))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    def median_hsv(shape, band):
        pixels = hsv[band_mask(hsv.shape[:2], shape, band) > 0]
        return tuple(float(v) for v in np.median(pixels, axis=0))

    coins = [
        Ellipse(round(s[0]), round(s[1]), s[2], s[3], s[4],
                median_hsv(s, INNER_BAND), median_hsv(s, OUTER_BAND))
        for s in raw
    ]
    return coins, blurred, raw
