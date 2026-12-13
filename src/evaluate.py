"""Score the pipeline on the labelled Roboflow photos: python -m src.evaluate"""

import csv
import json
from pathlib import Path

from src import classifier, cli, detector

DATA = Path("data/raw")
SPLITS = ("valid", "test")  # unaugmented: the train split holds flipped and brightened copies
OUT = Path("data/eval")
# Roboflow category names -> pipeline labels
LABELS = {"one": "1 EGP", "half": "50 PT", "quarter": "25 PT"}


def load_truth():
    """Yield (path, {pipeline label: coin count}) for each photo in SPLITS."""
    for split in SPLITS:
        folder = DATA / split
        coco = json.loads((folder / "_annotations.coco.json").read_text(encoding="utf-8"))
        names = {c["id"]: c["name"] for c in coco["categories"]}
        counts = {im["id"]: dict.fromkeys(LABELS.values(), 0) for im in coco["images"]}
        for a in coco["annotations"]:  # 'one' appears under two category ids: count by name
            counts[a["image_id"]][LABELS[names[a["category_id"]]]] += 1
        for im in coco["images"]:
            yield folder / im["file_name"], counts[im["id"]]


def total_egp(counts):
    return sum(n * classifier.VALUES_EGP[label] for label, n in counts.items())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for path, truth in load_truth():
        image = detector.load_image(path)
        circles, _, _ = detector.detect(image)
        coins, total, _ = classifier.classify(circles)
        cli.save(OUT / f"{path.stem}_annotated.jpg", cli.annotate(image, coins, total))
        pred = {label: sum(c.label == label for c in coins) for label in LABELS.values()}
        rows.append({
            "file": path.name,
            **{f"true {k}": truth[k] for k in LABELS.values()},
            "true_total": round(total_egp(truth), 2),
            **{f"pred {k}": pred[k] for k in LABELS.values()},
            "pred_total": round(total, 2),
        })

    with open(OUT / "results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    exact = sum(r["true_total"] == r["pred_total"] for r in rows)
    err = sum(abs(r["pred_total"] - r["true_total"]) for r in rows) / len(rows)
    print(f"Photos: {len(rows)} | exact total: {exact}/{len(rows)} | "
          f"mean abs total error: {err:.2f} EGP")
    print(f"Saved: {OUT / 'results.csv'}")


if __name__ == "__main__":
    main()
