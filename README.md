# Egyptian Coin Counter

Counts and totals Egyptian coins (25 PT, 50 PT, 1 EGP) in one overhead photo. It uses classical OpenCV steps you can inspect one by one, with no neural networks, and runs entirely on your computer.

Detected 73 of 84 coins (87%) and labelled 68 of those correctly (93%) on 13 labelled test photos.

**How it works:** Gaussian blur → Canny edges → outer contours with ellipse fitting → core vs. ring hue comparison (bimetallic → 1 EGP, silver → 25 PT, copper → 50 PT) → total value computation.

## Example results

![Seven coins, all labelled correctly: total 4.50 EGP](docs/result-1.jpg)

![Six of seven coins found: the 25 PT at bottom left is missed](docs/result-2.jpg)

## Demo

![Input and annotated output for five photos](docs/demo.gif)

Example photos: [Roboflow Egyptian Coins dataset](https://universe.roboflow.com/deltateam/egyptian-coins) (CC BY 4.0).

## Quick start

1. Install [Python 3.10 or newer](https://www.python.org/downloads/).
   On Windows, tick **Add python.exe to PATH** in the installer.
2. On this GitHub page, click **Code** > **Download ZIP**, then unzip it.
3. Put your overhead coin photos in `data/raw`, coins apart, on a plain background.
4. Start it:
   - **Windows:** double-click `run.bat` (or drag a photo onto it).
     If Windows shows "Windows protected your PC", click **More info** > **Run anyway**.
   - **Mac / Linux:** run `sh run.sh` in a terminal in this folder.

The first start downloads the requirements and takes a few minutes. Results are saved to `data/output`.

Options: `python -m src.cli photo.jpg --debug` also saves intermediate images to `data/debug`; `--px-per-mm` sets a known scale for the mm readout.

## Evaluation

Download the [Roboflow dataset](https://universe.roboflow.com/deltateam/egyptian-coins) in COCO format, unzip it into `data/raw` (so `data/raw/valid` and `data/raw/test` exist), then run `python -m src.evaluate`. It scores the 13 unaugmented photos and writes `data/eval/results.csv`.

## Results

Tested on the 13 unaugmented photos (84 coins) of the [Roboflow Egyptian Coins dataset](https://universe.roboflow.com/deltateam/egyptian-coins) (CC BY 4.0):

| | |
|---|---|
| Coins detected | 73 / 84 (87%) |
| Detected coins labelled correctly | 68 / 73 (93%) |
| Photos with the exact total | 4 / 13 |
| Mean total error | 0.63 EGP per photo |

The colour thresholds were tuned on these same photos, so expect lower scores on new photos.

## Limitations and how to fix them

| Limitation | Fix |
|---|---|
| 11 coins missed, mostly faint copper coins on the wood background | Shoot on a plain, contrasting background (as the project intends); or lower the Canny thresholds in `detector.py` (`CANNY`) and check the false detections |
| Silver and copper hues overlap at the edges, so some 25 PT / 50 PT are swapped | Fix lighting and white balance, then retune `SILVER_MIN_HUE` in `classifier.py` on your own labelled photos; add brightness or saturation as a second check |
| Thresholds are tuned on one camera (13 photos) | Label 20+ of your own photos and rerun `python -m src.evaluate` after every threshold change |
| Dataset photos are stretched to 640×640, so mm sizes are approximate | Use original, unstretched photos; size can then serve as a tie-breaker between 50 PT and 25 PT |
| Touching or overlapping coins merge into one outline | Keep coins apart, or split merged blobs with a distance transform and watershed |
| Any round object is counted as a coin | Add a reject rule (size range, or colour that is neither silver nor copper) |

## License

[MIT](LICENSE)
