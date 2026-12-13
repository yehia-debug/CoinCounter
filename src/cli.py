"""Command line entry point: python -m src.cli [photo ...] (default: every image in data/raw)"""

import argparse
from pathlib import Path

import cv2

from src import classifier, detector

RAW_DIR = Path("data/raw")
DEBUG_DIR = Path("data/debug")
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
GREEN, RED, BLUE = (0, 200, 0), (0, 0, 255), (255, 0, 0)
WHITE, BLACK = (255, 255, 255), (0, 0, 0)


def put_text(image, text, origin, scale=0.5):
    """White text with a black outline, readable on any background."""
    for color, thickness in ((BLACK, 3), (WHITE, 1)):
        cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                    thickness, cv2.LINE_AA)


def annotate(image, coins, total):
    out = image.copy()
    for c in coins:
        cv2.circle(out, (c.x, c.y), c.r, GREEN, 2)
        put_text(out, c.label, (c.x - 28, c.y - 4))
        put_text(out, f"{c.diameter_mm:.1f} mm", (c.x - 32, c.y + 16))
    # The banner is added above the photo so it never hides a coin.
    out = cv2.copyMakeBorder(out, 40, 0, 0, 0, cv2.BORDER_CONSTANT, value=BLACK)
    put_text(out, f"Count: {len(coins)} | Total: {total:.2f} EGP", (10, 28), 0.8)
    return out


def save(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"cannot write image: {path}")


def save_debug(stem, image, blurred, raw):
    save(DEBUG_DIR / f"{stem}_blurred.png", blurred)

    outlines = image.copy()
    for x, y, a, b, angle in raw:
        cv2.ellipse(outlines, ((x, y), (a, b), angle), RED, 1)
    save(DEBUG_DIR / f"{stem}_outlines.png", outlines)

    # Sampled zones: core outlined in red, ring in blue.
    rings = image.copy()
    for shape in raw:
        for band, color in ((detector.INNER_BAND, RED), (detector.OUTER_BAND, BLUE)):
            mask = detector.band_mask(image.shape[:2], shape, band)
            contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(rings, contours, -1, color, 1)
    save(DEBUG_DIR / f"{stem}_rings.png", rings)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Count and total Egyptian coins in a photo.")
    parser.add_argument("photos", nargs="*", type=Path,
                        help=f"coin photos (default: every image under {RAW_DIR})")
    parser.add_argument("--input", type=Path, help="one coin photo (same as a positional photo)")
    parser.add_argument("--output", type=Path,
                        help="annotated image, single photo only "
                             "(default: data/output/<name>_annotated.jpg)")
    parser.add_argument("--ref-mm", type=float, default=25.0,
                        help="real diameter of the largest coin in frame (default: 25.0)")
    parser.add_argument("--px-per-mm", type=float,
                        help=f"known scale, measured at width <= {detector.MAX_WIDTH} px; "
                             "overrides --ref-mm")
    parser.add_argument("--debug", action="store_true", help="save intermediate images")
    args = parser.parse_args(argv)

    photos = args.photos + ([args.input] if args.input else [])
    if not photos:
        photos = sorted(p for p in RAW_DIR.rglob("*") if p.suffix.lower() in IMAGE_TYPES)
        if not photos:
            parser.error(f"no photos given and none found in {RAW_DIR}")
    if args.output and len(photos) > 1:
        parser.error("--output works with a single photo only")

    for photo in photos:
        try:
            image = detector.load_image(photo)
            circles, blurred, raw = detector.detect(image)
            coins, total, scale = classifier.classify(circles, args.ref_mm, args.px_per_mm)
            output = args.output or Path("data/output") / f"{photo.stem}_annotated.jpg"
            save(output, annotate(image, coins, total))
            if args.debug:
                save_debug(photo.stem, image, blurred, raw)
        except (ValueError, OSError) as error:
            parser.error(str(error))

        print(f"== {photo}")
        for c in coins:
            print(f"{c.label:>5}  {c.diameter_mm:5.1f} mm  at ({c.x}, {c.y})")
        print(f"Count: {len(coins)} | Total: {total:.2f} EGP")
        if scale:
            print(f"Scale: {scale:.3f} px/mm")
        print(f"Saved: {output}")


if __name__ == "__main__":
    main()
