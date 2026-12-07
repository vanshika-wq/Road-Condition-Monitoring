"""Unit tests for Kaggle RDD4 dataset remapping, Norway exclusion, and FPS helper."""

from __future__ import annotations

from pathlib import Path

import yaml

from kaggle.train_kaggle import benchmark_fps, prepare_rdd4, remap_label_file


def test_remap_label_file_drops_class_3_and_remaps_4():
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as td:
        tmp = Path(td)
        src = tmp / "sample.txt"
        dst = tmp / "out.txt"
        src.write_text(
            "0 0.5 0.5 0.1 0.1\n"
            "3 0.2 0.2 0.1 0.1\n"
            "4 0.7 0.7 0.2 0.2\n"
            "1 0.3 0.3 0.1 0.1\n"
            "2 0.4 0.4 0.2 0.2\n",
            encoding="utf-8",
        )
        kept = remap_label_file(src, dst)
        assert kept == 4
        lines = dst.read_text(encoding="utf-8").splitlines()
        ids = [int(line.split()[0]) for line in lines]
        assert ids == [0, 3, 1, 2]


def test_prepare_rdd4_excludes_norway_and_writes_data_yaml(tmp_path: Path):
    src = tmp_path / "RDD_SPLIT"
    for split in ("train", "val", "test"):
        (src / split / "images").mkdir(parents=True)
        (src / split / "labels").mkdir(parents=True)
        (src / split / "images" / "India_001.jpg").write_bytes(b"fakejpg")
        (src / split / "labels" / "India_001.txt").write_text("4 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        (src / split / "images" / "Norway_001.jpg").write_bytes(b"fakejpg")
        (src / split / "labels" / "Norway_001.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    dst = tmp_path / "rdd4"
    yaml_path = prepare_rdd4(src, dst)
    assert yaml_path.exists()
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert cfg["nc"] == 4
    assert cfg["names"] == {0: "D00", 1: "D10", 2: "D20", 3: "D40"}

    for split in ("train", "val", "test"):
        imgs = [p.name for p in (dst / split / "images").iterdir()]
        assert imgs == ["India_001.jpg"]
        assert (dst / split / "labels" / "India_001.txt").read_text(encoding="utf-8").strip().startswith("3 ")


def test_benchmark_fps_runs_on_baseline_cpu():
    from ultralytics import YOLO

    m = YOLO("baseline/best.pt")
    fps = benchmark_fps(m.model, imgsz=320, device="cpu", warmup=1, runs=2)
    assert fps > 0.0
