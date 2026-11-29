"""Unit tests for the BDD100K → YOLO dataset converter."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from robot_nav_detection.data.bdd100k import convert_bdd100k


def _make_bdd_record(name: str, objects: list[dict]) -> dict:
    return {
        "name": name,
        "attributes": {},
        "labels": objects,
    }


def _make_label(category: str, x1: float, y1: float, x2: float, y2: float) -> dict:
    return {
        "category": category,
        "box2d": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
    }


class TestConvertBDD100K:
    def test_basic_conversion(self, tmp_path: Path) -> None:
        """Should convert a valid record with known categories to YOLO format."""
        # Create fake image (1x1 pixel PNG) in train split
        try:
            from PIL import Image as PILImage
        except ImportError:
            pytest.skip("Pillow not available")

        image_dir = tmp_path / "images"
        (image_dir / "train").mkdir(parents=True)

        img = PILImage.new("RGB", (100, 80))
        img.save(image_dir / "train" / "frame_01.jpg")

        records = [
            _make_bdd_record(
                "frame_01.jpg",
                [
                    _make_label("cone", 10, 10, 30, 40),
                    _make_label("stop sign", 50, 20, 80, 60),
                ],
            )
        ]
        labels_json = tmp_path / "labels.json"
        labels_json.write_text(json.dumps(records), encoding="utf-8")

        output_dir = tmp_path / "yolo_out"
        stats = convert_bdd100k(labels_json, image_dir, output_dir)

        assert stats["images"] == 1
        assert stats["objects"] == 2
        # YOLO label file should exist
        label_file = output_dir / "labels" / "train" / "frame_01.txt"
        assert label_file.is_file()
        lines = label_file.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2
        # First class should be cone (0), second stop_sign (2)
        classes = [int(ln.split()[0]) for ln in lines]
        assert 0 in classes
        assert 2 in classes

    def test_ignores_unknown_categories(self, tmp_path: Path) -> None:
        try:
            from PIL import Image as PILImage
        except ImportError:
            pytest.skip("Pillow not available")

        image_dir = tmp_path / "images"
        (image_dir / "train").mkdir(parents=True)
        img = PILImage.new("RGB", (100, 80))
        img.save(image_dir / "train" / "img2.jpg")

        records = [
            _make_bdd_record(
                "img2.jpg",
                [_make_label("car", 0, 0, 50, 50)],
            )
        ]
        labels_json = tmp_path / "labels2.json"
        labels_json.write_text(json.dumps(records), encoding="utf-8")

        output_dir = tmp_path / "yolo_out2"
        stats = convert_bdd100k(labels_json, image_dir, output_dir)
        # Image processed but no known objects
        assert stats["ignored_objects"] == 1
        label_file = output_dir / "labels" / "train" / "img2.txt"
        assert label_file.read_text().strip() == ""

    def test_yaml_written(self, tmp_path: Path) -> None:
        labels_json = tmp_path / "empty.json"
        labels_json.write_text("[]", encoding="utf-8")
        image_dir = tmp_path / "images"
        image_dir.mkdir()
        output_dir = tmp_path / "out"
        convert_bdd100k(labels_json, image_dir, output_dir)
        assert (output_dir / "data.yaml").is_file()
