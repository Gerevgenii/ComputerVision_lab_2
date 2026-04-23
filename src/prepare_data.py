from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any

import yaml

from src.common import ensure_dir, save_json, utc_timestamp


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_ALIASES = {
    "train": ["train"],
    "val": ["val", "valid", "validation"],
    "test": ["test"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--svhn-dir", type=Path, default=Path("data/raw/svhn_yolo"))
    parser.add_argument("--numberdet-dir", type=Path, default=Path("data/raw/numberdetection_v2"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--force", action="store_true", help="Remove existing converted folders before processing.")
    parser.add_argument("--strict", action="store_true", help="Fail on malformed label lines.")
    return parser.parse_args()


def is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def list_images(images_dir: Path) -> list[Path]:
    return sorted([p for p in images_dir.rglob("*") if is_image(p)])


def resolve_split_dirs(dataset_root: Path) -> dict[str, dict[str, Path]]:
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_root}")

    resolved: dict[str, dict[str, Path]] = {}
    for split, aliases in SPLIT_ALIASES.items():
        found = None
        for alias in aliases:
            candidate_pairs = [
                (dataset_root / alias / "images", dataset_root / alias / "labels"),
                (dataset_root / "images" / alias, dataset_root / "labels" / alias),
            ]
            for images_dir, labels_dir in candidate_pairs:
                if images_dir.is_dir() and labels_dir.is_dir():
                    found = {"images": images_dir, "labels": labels_dir, "source_alias": Path(alias)}
                    break
            if found is not None:
                break
        if found is None:
            aliases_str = ", ".join(aliases)
            raise FileNotFoundError(
                f"Cannot resolve split '{split}' in {dataset_root}. "
                f"Expected aliases [{aliases_str}] with YOLO layout images+labels."
            )
        resolved[split] = found
    return resolved


def convert_label_file(src_label: Path, dst_label: Path, strict: bool) -> tuple[int, int]:
    lines = src_label.read_text(encoding="utf-8").splitlines()
    converted: list[str] = []
    invalid = 0
    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        parts = raw.split()
        if len(parts) < 5:
            invalid += 1
            if strict:
                raise ValueError(f"Malformed label line in {src_label}: '{raw}'")
            continue
        coords = parts[1:5]
        try:
            for value in coords:
                float(value)
        except ValueError:
            invalid += 1
            if strict:
                raise ValueError(f"Non-numeric bbox coords in {src_label}: '{raw}'")
            continue
        converted.append(f"0 {' '.join(coords)}")

    ensure_dir(dst_label.parent)
    if converted:
        dst_label.write_text("\n".join(converted) + "\n", encoding="utf-8")
    else:
        dst_label.write_text("", encoding="utf-8")
    return len(converted), invalid


def convert_dataset(
    dataset_name: str,
    source_root: Path,
    out_dir: Path,
    force: bool,
    strict: bool,
) -> dict[str, Any]:
    split_dirs = resolve_split_dirs(source_root)
    target_root = out_dir / f"{dataset_name}_oneclass"
    if target_root.exists():
        if force:
            shutil.rmtree(target_root)
        else:
            raise FileExistsError(
                f"Target directory already exists: {target_root}. "
                "Use --force to rebuild one-class conversion."
            )

    summary_splits: dict[str, Any] = {}
    total_images = 0
    total_boxes = 0
    total_invalid_lines = 0
    total_missing_labels = 0

    for split in ["train", "val", "test"]:
        src_images = split_dirs[split]["images"]
        src_labels = split_dirs[split]["labels"]

        dst_images = target_root / split / "images"
        dst_labels = target_root / split / "labels"
        ensure_dir(dst_images)
        ensure_dir(dst_labels)

        images = list_images(src_images)
        split_boxes = 0
        split_invalid = 0
        split_missing = 0

        for image_path in images:
            rel_path = image_path.relative_to(src_images)
            dst_image_path = dst_images / rel_path
            dst_label_path = (dst_labels / rel_path).with_suffix(".txt")
            src_label_path = (src_labels / rel_path).with_suffix(".txt")

            ensure_dir(dst_image_path.parent)
            shutil.copy2(image_path, dst_image_path)

            if src_label_path.exists():
                boxes_count, invalid_count = convert_label_file(src_label_path, dst_label_path, strict=strict)
                split_boxes += boxes_count
                split_invalid += invalid_count
            else:
                split_missing += 1
                ensure_dir(dst_label_path.parent)
                dst_label_path.write_text("", encoding="utf-8")

        summary_splits[split] = {
            "source_images_dir": str(src_images.resolve()),
            "source_labels_dir": str(src_labels.resolve()),
            "num_images": len(images),
            "num_boxes": split_boxes,
            "num_invalid_label_lines": split_invalid,
            "num_images_without_label_file": split_missing,
        }
        total_images += len(images)
        total_boxes += split_boxes
        total_invalid_lines += split_invalid
        total_missing_labels += split_missing

    yaml_path = out_dir / f"{dataset_name}_oneclass.yaml"
    yaml_payload = {
        "path": str(target_root.resolve()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": 1,
        "names": ["number"],
    }
    ensure_dir(yaml_path.parent)
    yaml_path.write_text(yaml.safe_dump(yaml_payload, sort_keys=False, allow_unicode=True), encoding="utf-8")

    return {
        "dataset_name": dataset_name,
        "source_root": str(source_root.resolve()),
        "output_root": str(target_root.resolve()),
        "yaml_path": str(yaml_path.resolve()),
        "totals": {
            "num_images": total_images,
            "num_boxes": total_boxes,
            "num_invalid_label_lines": total_invalid_lines,
            "num_images_without_label_file": total_missing_labels,
        },
        "splits": summary_splits,
    }


def main() -> None:
    args = parse_args()
    ensure_dir(args.out_dir)

    svhn_summary = convert_dataset(
        dataset_name="svhn",
        source_root=args.svhn_dir,
        out_dir=args.out_dir,
        force=args.force,
        strict=args.strict,
    )
    numberdet_summary = convert_dataset(
        dataset_name="numberdet",
        source_root=args.numberdet_dir,
        out_dir=args.out_dir,
        force=args.force,
        strict=args.strict,
    )

    payload = {
        "generated_at_utc": utc_timestamp(),
        "one_class_name": "number",
        "one_class_id": 0,
        "datasets": {
            "svhn": svhn_summary,
            "numberdet": numberdet_summary,
        },
    }
    save_json(args.out_dir / "summary.json", payload)
    print(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True))


if __name__ == "__main__":
    main()

