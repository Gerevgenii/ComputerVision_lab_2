from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image
from ultralytics import YOLO

from src.common import ensure_dir, resolve_device, save_json


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data-yaml", type=Path, default=Path("data/processed/svhn_oneclass.yaml"))
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--match-iou-thres", type=float, default=0.5)
    parser.add_argument("--max-images", type=int, default=0, help="0 means evaluate all images.")
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--metrics-dir", type=Path, default=Path("artifacts/metrics"))
    parser.add_argument("--comparison-csv", type=Path, default=Path("artifacts/metrics/comparison.csv"))
    return parser.parse_args()


def safe_float(value: Any) -> float:
    try:
        parsed = float(value)
        if math.isinf(parsed) or math.isnan(parsed):
            return 0.0
        return parsed
    except (TypeError, ValueError):
        return 0.0


def derive_run_name(weights: Path) -> str:
    if weights.name in {"best.pt", "last.pt"} and weights.parent.name == "weights":
        return weights.parent.parent.name
    return weights.stem


def resolve_relative_path(raw_path: str, root_path: Path | None, txt_parent: Path | None = None) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    if txt_parent is not None:
        candidate = txt_parent / path
        if candidate.exists():
            return candidate
    if root_path is not None:
        return root_path / path
    return path


def collect_images_from_spec(spec: Any, root_path: Path | None) -> list[Path]:
    specs = spec if isinstance(spec, list) else [spec]
    out: list[Path] = []
    for entry in specs:
        if not isinstance(entry, str):
            continue
        resolved = resolve_relative_path(entry, root_path)
        if resolved.is_dir():
            out.extend([p for p in resolved.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS and p.is_file()])
            continue
        if resolved.is_file():
            if resolved.suffix.lower() == ".txt":
                lines = resolved.read_text(encoding="utf-8").splitlines()
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                    image_path = resolve_relative_path(line, root_path, txt_parent=resolved.parent)
                    if image_path.exists() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                        out.append(image_path)
            elif resolved.suffix.lower() in IMAGE_EXTENSIONS:
                out.append(resolved)
    deduped = sorted({p.resolve() for p in out})
    return deduped


def load_split_images(data_yaml: Path, split: str) -> list[Path]:
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid YAML format in {data_yaml}")

    split_key = split
    if split_key not in cfg and split_key == "val" and "valid" in cfg:
        split_key = "valid"
    if split_key not in cfg:
        raise KeyError(f"Split '{split}' not found in {data_yaml}")

    root_path = None
    if "path" in cfg and cfg["path"]:
        root_path = Path(cfg["path"])
        if not root_path.is_absolute():
            root_path = (data_yaml.parent / root_path).resolve()
    return collect_images_from_spec(cfg[split_key], root_path=root_path)


def image_to_label_path(image_path: Path) -> Path:
    parts = list(image_path.parts)
    for idx, value in enumerate(parts):
        if value == "images":
            parts[idx] = "labels"
            return Path(*parts).with_suffix(".txt")
    return image_path.with_suffix(".txt")


def load_gt_boxes(label_path: Path, image_width: int, image_height: int) -> np.ndarray:
    if not label_path.exists():
        return np.empty((0, 4), dtype=np.float32)

    boxes = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            x_center = float(parts[1]) * image_width
            y_center = float(parts[2]) * image_height
            box_w = float(parts[3]) * image_width
            box_h = float(parts[4]) * image_height
        except ValueError:
            continue
        x1 = max(0.0, x_center - box_w / 2.0)
        y1 = max(0.0, y_center - box_h / 2.0)
        x2 = min(float(image_width), x_center + box_w / 2.0)
        y2 = min(float(image_height), y_center + box_h / 2.0)
        boxes.append([x1, y1, x2, y2])
    if not boxes:
        return np.empty((0, 4), dtype=np.float32)
    return np.asarray(boxes, dtype=np.float32)


def pairwise_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    a = boxes_a[:, None, :]
    b = boxes_b[None, :, :]
    inter_x1 = np.maximum(a[..., 0], b[..., 0])
    inter_y1 = np.maximum(a[..., 1], b[..., 1])
    inter_x2 = np.minimum(a[..., 2], b[..., 2])
    inter_y2 = np.minimum(a[..., 3], b[..., 3])
    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter_area
    union = np.maximum(union, 1e-9)
    return inter_area / union


def greedy_match_ious(gt_boxes: np.ndarray, pred_boxes: np.ndarray, threshold: float) -> list[float]:
    if gt_boxes.size == 0 or pred_boxes.size == 0:
        return []
    iou_matrix = pairwise_iou(gt_boxes, pred_boxes)
    pairs = []
    for i in range(iou_matrix.shape[0]):
        for j in range(iou_matrix.shape[1]):
            iou = float(iou_matrix[i, j])
            if iou >= threshold:
                pairs.append((iou, i, j))
    pairs.sort(key=lambda item: item[0], reverse=True)

    used_gt: set[int] = set()
    used_pred: set[int] = set()
    matched_ious: list[float] = []
    for iou, gt_idx, pred_idx in pairs:
        if gt_idx in used_gt or pred_idx in used_pred:
            continue
        used_gt.add(gt_idx)
        used_pred.add(pred_idx)
        matched_ious.append(iou)
    return matched_ious


def compute_mean_iou(
    model: YOLO,
    image_paths: list[Path],
    device: str,
    imgsz: int,
    conf: float,
    iou: float,
    max_det: int,
    match_iou_thres: float,
) -> dict[str, Any]:
    if not image_paths:
        return {
            "mean_iou": 0.0,
            "evaluated_images": 0,
            "gt_boxes_total": 0,
            "pred_boxes_total": 0,
            "matched_boxes": 0,
        }

    matched_ious: list[float] = []
    gt_total = 0
    pred_total = 0
    evaluated_images = 0

    source_images = [str(path) for path in image_paths]
    predictions = model.predict(
        source=source_images,
        stream=True,
        verbose=False,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        max_det=max_det,
        device=device,
    )

    for idx, result in enumerate(predictions):
        image_path = Path(result.path)
        if not image_path.exists():
            if idx < len(image_paths):
                image_path = image_paths[idx]
            else:
                continue
        if not image_path.exists():
            continue
        with Image.open(image_path) as img:
            width, height = img.size
        gt_boxes = load_gt_boxes(image_to_label_path(image_path), image_width=width, image_height=height)
        if result.boxes is not None and len(result.boxes) > 0:
            pred_boxes = result.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
        else:
            pred_boxes = np.empty((0, 4), dtype=np.float32)

        gt_total += int(len(gt_boxes))
        pred_total += int(len(pred_boxes))
        evaluated_images += 1

        matched = greedy_match_ious(gt_boxes, pred_boxes, threshold=match_iou_thres)
        matched_ious.extend(matched)

    mean_iou = float(np.mean(matched_ious)) if matched_ious else 0.0
    return {
        "mean_iou": mean_iou,
        "evaluated_images": evaluated_images,
        "gt_boxes_total": gt_total,
        "pred_boxes_total": pred_total,
        "matched_boxes": len(matched_ious),
    }


def update_comparison_csv(path: Path, row: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    existing_rows: list[dict[str, str]] = []
    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for old_row in reader:
                if old_row.get("run_name") == str(row["run_name"]) and old_row.get("split") == str(row["split"]):
                    continue
                existing_rows.append(old_row)

    normalized_row = {k: str(v) for k, v in row.items()}
    existing_rows.append(normalized_row)
    fieldnames = list(normalized_row.keys())

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(existing_rows)


def main() -> None:
    args = parse_args()
    if not args.weights.exists():
        raise FileNotFoundError(f"Weights file does not exist: {args.weights}")
    if not args.data_yaml.exists():
        raise FileNotFoundError(f"Data YAML does not exist: {args.data_yaml}")

    run_name = args.run_name.strip() or derive_run_name(args.weights)
    device = resolve_device(args.device)
    model = YOLO(str(args.weights))

    val_result = model.val(
        data=str(args.data_yaml),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        device=device,
        verbose=False,
    )
    box_metrics = getattr(val_result, "box", None)
    precision = safe_float(getattr(box_metrics, "mp", 0.0)) if box_metrics is not None else 0.0
    recall = safe_float(getattr(box_metrics, "mr", 0.0)) if box_metrics is not None else 0.0
    map50 = safe_float(getattr(box_metrics, "map50", 0.0)) if box_metrics is not None else 0.0
    map50_95 = safe_float(getattr(box_metrics, "map", 0.0)) if box_metrics is not None else 0.0

    image_paths = load_split_images(args.data_yaml, args.split)
    if args.max_images > 0:
        image_paths = image_paths[: args.max_images]

    iou_payload = compute_mean_iou(
        model=model,
        image_paths=image_paths,
        device=device,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        match_iou_thres=args.match_iou_thres,
    )

    payload = {
        "run_name": run_name,
        "weights": str(args.weights.resolve()),
        "data_yaml": str(args.data_yaml.resolve()),
        "split": args.split,
        "precision": precision,
        "recall": recall,
        "map50": map50,
        "map50_95": map50_95,
        "mean_iou": iou_payload["mean_iou"],
        "match_iou_thres": args.match_iou_thres,
        "evaluated_images": iou_payload["evaluated_images"],
        "gt_boxes_total": iou_payload["gt_boxes_total"],
        "pred_boxes_total": iou_payload["pred_boxes_total"],
        "matched_boxes": iou_payload["matched_boxes"],
        "target_acceptance_map50": 0.6,
        "acceptance_passed": map50 >= 0.6,
    }

    ensure_dir(args.metrics_dir)
    metrics_json_path = args.metrics_dir / f"{run_name}_svhn_{args.split}.json"
    save_json(metrics_json_path, payload)
    update_comparison_csv(args.comparison_csv, payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
