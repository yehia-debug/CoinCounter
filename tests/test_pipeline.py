"""Pipeline tests on synthetic coin images (drawn at 4 px/mm)."""

import cv2
import numpy as np
import pytest

from src import classifier, cli, detector

# Silver is bluish, as on the real photos (hue ~97); copper is hue ~22 here.
GOLD, SILVER, BACKGROUND = (60, 170, 210), (200, 183, 129), (40, 40, 40)  # BGR
PX_PER_MM = 4
# (x, y, diameter_mm, ring color, core color)
SCENE = [
    (120, 150, 21, SILVER, SILVER),  # 25 PT
    (300, 150, 23, GOLD, GOLD),      # 50 PT
    (500, 150, 25, SILVER, GOLD),    # 1 EGP, bimetallic
    (700, 150, 25, GOLD, GOLD),      # 50 PT as large as 1 EGP
]


def draw_scene():
    image = np.full((300, 820, 3), BACKGROUND, np.uint8)
    for x, y, mm, ring, core in SCENE:
        r = mm * PX_PER_MM // 2
        cv2.circle(image, (x, y), r, ring, -1, cv2.LINE_AA)
        cv2.circle(image, (x, y), round(0.65 * r), core, -1, cv2.LINE_AA)
    return image


def detect_sorted(image):
    return sorted(detector.detect(image)[0], key=lambda c: c.x)


def test_detects_every_coin_once():
    circles = detect_sorted(draw_scene())
    assert len(circles) == len(SCENE)
    for c, (x, y, mm, _, _) in zip(circles, SCENE):
        assert (c.x, c.y) == pytest.approx((x, y), abs=3)
        assert c.r == pytest.approx(mm * PX_PER_MM / 2, abs=3)


def test_high_contrast_core_does_not_shrink_the_coin():
    image = np.full((300, 300, 3), BACKGROUND, np.uint8)
    cv2.circle(image, (150, 150), 50, (230, 230, 230), -1, cv2.LINE_AA)
    cv2.circle(image, (150, 150), 32, (20, 90, 130), -1, cv2.LINE_AA)
    assert [c.r for c in detector.detect(image)[0]] == pytest.approx([50], abs=3)


def test_remove_overlaps_keeps_largest_and_touching_neighbors():
    shapes = [(100, 100, 60, 60, 0), (102, 101, 100, 100, 0), (200, 100, 100, 100, 0)]
    assert sorted(detector.remove_overlaps(shapes)) == [(102, 101, 100, 100, 0), (200, 100, 100, 100, 0)]


def test_calibration():
    circles = detect_sorted(draw_scene())
    assert classifier.calibrate(circles) == pytest.approx(PX_PER_MM, rel=0.04)
    assert classifier.calibrate(circles, px_per_mm=5.5) == 5.5
    with pytest.raises(ValueError):
        classifier.calibrate(circles, px_per_mm=0)


def test_colour_rules_on_synthetic_coins():
    circles = detect_sorted(draw_scene())
    coins, total, _ = classifier.classify(circles)
    # Colour decides, so the 25 mm copper coin is 50 PT, not 1 EGP.
    assert [c.label for c in coins] == ["25 PT", "50 PT", "1 EGP", "50 PT"]
    assert total == 2.25


def test_empty_frame():
    empty = np.full((300, 300, 3), BACKGROUND, np.uint8)
    assert classifier.classify(detector.detect(empty)[0]) == ([], 0.0, None)


def test_cli_writes_resized_output_and_debug_images(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    cv2.imwrite("coins.png", cv2.resize(draw_scene(), None, fx=2, fy=2))
    cli.main(["--input", "coins.png", "--debug"])
    assert "Count: 4 | Total: 2.25 EGP" in capsys.readouterr().out
    assert cv2.imread("data/output/coins_annotated.jpg").shape[1] == detector.MAX_WIDTH
    for name in ("blurred", "outlines", "rings"):
        assert (tmp_path / "data" / "debug" / f"coins_{name}.png").exists()


def test_cli_defaults_to_every_photo_in_raw(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "raw" / "sub").mkdir(parents=True)
    cv2.imwrite("data/raw/a.png", draw_scene())
    cv2.imwrite("data/raw/sub/b.jpg", draw_scene())
    cli.main([])
    assert capsys.readouterr().out.count("Total: 2.25 EGP") == 2
    assert (tmp_path / "data" / "output" / "b_annotated.jpg").exists()


def test_cli_without_photos_explains_where_to_put_them(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        cli.main([])
    assert "data" in capsys.readouterr().err


def test_cli_rejects_unreadable_input(tmp_path, capsys):
    with pytest.raises(SystemExit):
        cli.main(["--input", str(tmp_path / "missing.jpg")])
    assert "cannot read image" in capsys.readouterr().err
