from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import tarfile
import urllib.request
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from PIL import Image


TRAIN_URL = "http://ufldl.stanford.edu/housenumbers/train.tar.gz"
TEST_URL = "http://ufldl.stanford.edu/housenumbers/test.tar.gz"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw/svhn_yolo"))
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--force-extract", action="store_true")
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--keep-archives", action="store_true")
    return parser.parse_args()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def download_file(url: str, target_path: Path, force_download: bool) -> None:
    if target_path.exists() and not force_download:
        print(f"[download] skip existing: {target_path}")
        return
    ensure_dir(target_path.parent)
    print(f"[download] {url} -> {target_path}")
    urllib.request.urlretrieve(url, target_path)


def safe_extract(tar: tarfile.TarFile, path: Path) -> None:
    path_abs = path.resolve()
    for member in tar.getmembers():
        member_path = (path / member.name).resolve()
        if not str(member_path).startswith(str(path_abs)):
            raise RuntimeError(f"Blocked path traversal while extracting: {member.name}")
    tar.extractall(path=path)


def extract_tar(archive_path: Path, destination_dir: Path, force_extract: bool) -> None:
    with tarfile.open(archive_path, "r:gz") as tar:
        top_level_dirs = sorted({Path(m.name).parts[0] for m in tar.getmembers() if m.name and "/" in m.name})

    if not top_level_dirs:
        raise RuntimeError(f"Could not infer top-level directories in {archive_path}")

    should_extract = force_extract
    if not should_extract:
        for top in top_level_dirs:
            if not (destination_dir / top).exists():
                should_extract = True
                break

    if not should_extract:
        print(f"[extract] skip existing: {archive_path}")
        return

    print(f"[extract] {archive_path} -> {destination_dir}")
    ensure_dir(destination_dir)
    with tarfile.open(archive_path, "r:gz") as tar:
        safe_extract(tar, destination_dir)


class DigitStructReader:
    def __init__(self, mat_path: Path):
        self.mat_path = mat_path
        self.file = h5py.File(mat_path, "r")
        self.name_ds = self.file["digitStruct"]["name"]
        self.bbox_ds = self.file["digitStruct"]["bbox"]

    def __len__(self) -> int:
        return len(self.name_ds)

    def close(self) -> None:
        self.file.close()

    def image_name(self, idx: int) -> str:
        ref = self.name_ds[idx][0]
        raw = self.file[ref][()]
        return "".join(chr(int(x)) for x in raw.flatten())

    def _read_numeric_field(self, bbox_group: h5py.Group, key: str) -> list[float]:
        field = bbox_group[key]
        data = field[()]
        if data.dtype.kind == "O":
            refs = data.flatten()
            values: list[float] = []
            for ref in refs:
                ref_data = self.file[ref][()]
                values.append(float(np.array(ref_data).squeeze()))
            return values
        return [float(x) for x in data.flatten()]

    def boxes(self, idx: int) -> list[dict[str, float]]:
        bbox_ref = self.bbox_ds[idx][0]
        bbox_group = self.file[bbox_ref]

        labels = self._read_numeric_field(bbox_group, "label")
        lefts = self._read_numeric_field(bbox_group, "left")
        tops = self._read_numeric_field(bbox_group, "top")
        widths = self._read_numeric_field(bbox_group, "width")
        heights = self._read_numeric_field(bbox_group, "height")

        length = min(len(labels), len(lefts), len(tops), len(widths), len(heights))
        out: list[dict[str, float]] = []
        for i in range(length):
            out.append(
                {
                    "label": labels[i],
                    "left": lefts[i],
                    "top": tops[i],
                    "width": widths[i],
                    "height": heights[i],
                }
            )
        return out


def to_yolo_line(box: dict[str, float], image_width: int, image_height: int) -> str | None:
    left = float(box["left"])
    top = float(box["top"])
    width = float(box["width"])
    height = float(box["height"])
    class_id = int(box["label"]) % 10

    x1 = max(0.0, left)
    y1 = max(0.0, top)
    x2 = min(float(image_width), left + width)
    y2 = min(float(image_height), top + height)
    bbox_w = x2 - x1
    bbox_h = y2 - y1

    if bbox_w <= 0.0 or bbox_h <= 0.0:
        return None

    x_center = (x1 + x2) / 2.0 / float(image_width)
    y_center = (y1 + y2) / 2.0 / float(image_height)
    norm_w = bbox_w / float(image_width)
    norm_h = bbox_h / float(image_height)
    return f"{class_id} {x_center:.8f} {y_center:.8f} {norm_w:.8f} {norm_h:.8f}"


def link_or_copy(src: Path, dst: Path) -> None:
    ensure_dir(dst.parent)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def write_labels(path: Path, lines: list[str]) -> None:
    ensure_dir(path.parent)
    if lines:
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        path.write_text("", encoding="utf-8")


def process_split(
    source_dir: Path,
    output_root: Path,
    split_name: str,
    reader: DigitStructReader,
    val_names: set[str] | None = None,
) -> dict[str, Any]:
    stats = {
        "images": 0,
        "boxes": 0,
        "empty_labels": 0,
        "missing_images": 0,
    }

    total = len(reader)
    for idx in range(total):
        if idx % 1000 == 0:
            print(f"[{split_name}] {idx}/{total}")

        image_name = reader.image_name(idx)
        src_image = source_dir / image_name
        if not src_image.exists():
            stats["missing_images"] += 1
            continue

        dst_split = split_name
        if split_name == "train" and val_names is not None and image_name in val_names:
            dst_split = "val"

        dst_image = output_root / dst_split / "images" / image_name
        dst_label = output_root / dst_split / "labels" / (Path(image_name).stem + ".txt")

        link_or_copy(src_image, dst_image)
        with Image.open(src_image) as img:
            width, height = img.size

        yolo_lines: list[str] = []
        for box in reader.boxes(idx):
            line = to_yolo_line(box, image_width=width, image_height=height)
            if line is not None:
                yolo_lines.append(line)

        write_labels(dst_label, yolo_lines)
        stats["images"] += 1
        stats["boxes"] += len(yolo_lines)
        if not yolo_lines:
            stats["empty_labels"] += 1

    print(f"[{split_name}] done: {stats}")
    return stats


def write_data_yaml(output_dir: Path) -> None:
    data_yaml = output_dir / "data.yaml"
    names = [str(i) for i in range(10)]
    payload = [
        f"path: {output_dir.resolve()}",
        "train: train/images",
        "val: val/images",
        "test: test/images",
        "nc: 10",
        "names:",
    ] + [f"  - {name}" for name in names]
    data_yaml.write_text("\n".join(payload) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if not (0.0 < args.val_ratio < 1.0):
        raise ValueError("--val-ratio must be in (0, 1)")

    output_dir = args.output_dir
    downloads_dir = output_dir / "downloads"
    source_dir = output_dir / "_source"

    train_archive = downloads_dir / "train.tar.gz"
    test_archive = downloads_dir / "test.tar.gz"

    download_file(TRAIN_URL, train_archive, force_download=args.force_download)
    download_file(TEST_URL, test_archive, force_download=args.force_download)

    extract_tar(train_archive, source_dir, force_extract=args.force_extract)
    extract_tar(test_archive, source_dir, force_extract=args.force_extract)

    source_train = source_dir / "train"
    source_test = source_dir / "test"
    if not source_train.exists() or not source_test.exists():
        raise RuntimeError("Expected extracted directories '_source/train' and '_source/test'")

    if args.force_rebuild:
        for split in ["train", "val", "test"]:
            shutil.rmtree(output_dir / split, ignore_errors=True)

    for split in ["train", "val", "test"]:
        ensure_dir(output_dir / split / "images")
        ensure_dir(output_dir / split / "labels")

    train_reader = DigitStructReader(source_train / "digitStruct.mat")
    try:
        train_names = [train_reader.image_name(i) for i in range(len(train_reader))]
    finally:
        train_reader.close()

    rng = random.Random(args.seed)
    val_count = int(len(train_names) * args.val_ratio)
    val_names = set(rng.sample(train_names, val_count))
    print(f"[split] train images={len(train_names)} val_count={val_count}")

    train_reader = DigitStructReader(source_train / "digitStruct.mat")
    try:
        train_stats = process_split(
            source_dir=source_train,
            output_root=output_dir,
            split_name="train",
            reader=train_reader,
            val_names=val_names,
        )
    finally:
        train_reader.close()

    test_reader = DigitStructReader(source_test / "digitStruct.mat")
    try:
        test_stats = process_split(
            source_dir=source_test,
            output_root=output_dir,
            split_name="test",
            reader=test_reader,
            val_names=None,
        )
    finally:
        test_reader.close()

    write_data_yaml(output_dir)

    summary = {
        "source": {
            "train_url": TRAIN_URL,
            "test_url": TEST_URL,
            "train_archive": str(train_archive.resolve()),
            "test_archive": str(test_archive.resolve()),
        },
        "split_config": {
            "val_ratio": args.val_ratio,
            "seed": args.seed,
            "val_count": len(val_names),
        },
        "stats": {
            "train_or_val_total_images": train_stats["images"],
            "test_total_images": test_stats["images"],
            "train_boxes_plus_val_boxes": train_stats["boxes"],
            "test_boxes": test_stats["boxes"],
        },
        "per_stage": {
            "train_stage": train_stats,
            "test_stage": test_stats,
        },
    }
    (output_dir / "summary_download.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if not args.keep_archives:
        for archive in [train_archive, test_archive]:
            if archive.exists():
                archive.unlink()
        if downloads_dir.exists() and not any(downloads_dir.iterdir()):
            downloads_dir.rmdir()


if __name__ == "__main__":
    main()

