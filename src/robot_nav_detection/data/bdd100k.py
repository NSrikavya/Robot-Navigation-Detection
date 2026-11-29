"""Convert BDD100K detection JSON labels into a compact YOLO dataset."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


ALIASES = {
    "cone": 0,
    "traffic cone": 0,
    "barrier": 1,
    "road barrier": 1,
    "construction barrier": 1,
    "stop sign": 2,
    "stop_sign": 2,
}
CLASS_NAMES = ["cone", "barrier", "stop_sign"]


def convert_bdd100k(labels_json: Path, image_dir: Path, output_dir: Path) -> dict[str, int]:
    """Convert BDD100K-style ``box2d`` labels; unsupported categories are skipped."""
    records = json.loads(labels_json.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("BDD labels JSON must contain a list of frame records.")
    output_dir.mkdir(parents=True, exist_ok=True)
    stats = {"images": 0, "objects": 0, "unmatched_images": 0, "ignored_objects": 0}
    for split in ("train", "val"):
        source_dir = image_dir / split
        if not source_dir.is_dir():
            continue
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        for record in records:
            filename = record.get("name")
            if not filename:
                continue
            source = source_dir / filename
            if not source.is_file():
                continue
            try:
                from PIL import Image
            except ImportError as exc:
                raise RuntimeError("Dataset conversion requires Pillow.") from exc
            with Image.open(source) as image:
                width, height = image.size
            if width <= 0 or height <= 0:
                continue
            target_image = output_dir / "images" / split / filename
            shutil.copy2(source, target_image)
            rows: list[str] = []
            for obj in record.get("labels", []):
                category = str(obj.get("category", "")).strip().lower()
                class_id = ALIASES.get(category)
                box = obj.get("box2d") or {}
                if class_id is None or not all(k in box for k in ("x1", "y1", "x2", "y2")):
                    stats["ignored_objects"] += 1
                    continue
                x1, y1 = max(0.0, float(box["x1"])), max(0.0, float(box["y1"]))
                x2, y2 = min(float(width), float(box["x2"])), min(float(height), float(box["y2"]))
                if x2 <= x1 or y2 <= y1:
                    stats["ignored_objects"] += 1
                    continue
                cx, cy = (x1 + x2) / (2 * width), (y1 + y2) / (2 * height)
                rows.append(f"{class_id} {cx:.6f} {cy:.6f} {(x2-x1)/width:.6f} {(y2-y1)/height:.6f}")
            (output_dir / "labels" / split / f"{Path(filename).stem}.txt").write_text(
                "\n".join(rows) + ("\n" if rows else ""), encoding="utf-8"
            )
            stats["images"] += 1
            stats["objects"] += len(rows)
    yaml_text = (
        f"path: {output_dir.resolve().as_posix()}\n"
        "train: images/train\nval: images/val\n"
        "names:\n  0: cone\n  1: barrier\n  2: stop_sign\n"
    )
    (output_dir / "data.yaml").write_text(yaml_text, encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True, help="BDD detection labels JSON")
    parser.add_argument("--images", type=Path, required=True, help="Directory containing train/ and val/")
    parser.add_argument("--output", type=Path, default=Path("data/bdd_yolo"))
    args = parser.parse_args()
    stats = convert_bdd100k(args.labels, args.images, args.output)
    print(json.dumps(stats, indent=2))
    print(f"YOLO dataset config: {args.output / 'data.yaml'}")


if __name__ == "__main__":
    main()
