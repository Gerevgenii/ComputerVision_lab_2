from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

from src.common import ensure_dir, resolve_device, save_json, utc_timestamp


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, default=Path("data/custom/city_photos/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/city_inference"))
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=300)
    return parser.parse_args()


def is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def collect_images(input_dir: Path) -> list[Path]:
    return sorted([p for p in input_dir.rglob("*") if is_image(p)])


def draw_boxes(image: Image.Image, detections: list[dict[str, Any]]) -> Image.Image:
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for det in detections:
        x1, y1, x2, y2 = det["xyxy"]
        x1, x2 = sorted((float(x1), float(x2)))
        y1, y2 = sorted((float(y1), float(y2)))
        conf = det["confidence"]
        cls_id = det["class_id"]
        label = f"{cls_id}:{conf:.2f}"

        draw.rectangle([x1, y1, x2, y2], outline=(255, 64, 64), width=3)
        text_bbox = draw.textbbox((x1, y1), label, font=font)
        tx1, ty1, tx2, ty2 = text_bbox
        draw.rectangle([tx1 - 2, ty1 - 2, tx2 + 2, ty2 + 2], fill=(255, 64, 64))
        draw.text((x1, y1), label, fill=(255, 255, 255), font=font)
    return canvas


def write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    if not rows:
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image", "num_detections", "avg_conf", "max_conf", "annotated_path"])
        return
    fieldnames = ["image", "num_detections", "avg_conf", "max_conf", "annotated_path"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    if not args.weights.exists():
        raise FileNotFoundError(f"Weights file does not exist: {args.weights}")
    if not args.input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {args.input_dir}")

    images = collect_images(args.input_dir)
    if not images:
        raise RuntimeError(
            f"No images found in {args.input_dir}. "
            "Put your city photos into data/custom/city_photos/raw."
        )

    run_name = args.run_name.strip() or f"infer_city_{utc_timestamp()}"
    run_dir = args.output_dir / run_name
    images_out_dir = run_dir / "images"
    ensure_dir(images_out_dir)

    device = resolve_device(args.device)
    model = YOLO(str(args.weights))
    prediction_iter = model.predict(
        source=[str(p) for p in images],
        stream=True,
        verbose=False,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        device=device,
    )

    all_predictions: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    input_root = args.input_dir.resolve()
    for idx, result in enumerate(prediction_iter):
        image_path = Path(result.path)
        if not image_path.exists():
            if idx < len(images):
                image_path = images[idx]
            else:
                continue
        image_path = image_path.resolve()
        if not image_path.exists():
            continue
        rel_path = image_path.relative_to(input_root) if image_path.is_relative_to(input_root) else Path(image_path.name)
        annotated_path = images_out_dir / rel_path
        ensure_dir(annotated_path.parent)

        detections: list[dict[str, Any]] = []
        if result.boxes is not None and len(result.boxes) > 0:
            xyxy = result.boxes.xyxy.detach().cpu().numpy()
            confs = result.boxes.conf.detach().cpu().numpy()
            classes = result.boxes.cls.detach().cpu().numpy().astype(int)
            for idx in range(len(xyxy)):
                detections.append(
                    {
                        "box_index": int(idx),
                        "xyxy": [float(v) for v in xyxy[idx].tolist()],
                        "confidence": float(confs[idx]),
                        "class_id": int(classes[idx]),
                    }
                )

        with Image.open(image_path) as image_src:
            image = image_src.convert("RGB")
            annotated = draw_boxes(image, detections)
            annotated.save(annotated_path)

        avg_conf = sum(d["confidence"] for d in detections) / len(detections) if detections else 0.0
        max_conf = max((d["confidence"] for d in detections), default=0.0)
        summary_rows.append(
            {
                "image": str(rel_path),
                "num_detections": len(detections),
                "avg_conf": f"{avg_conf:.6f}",
                "max_conf": f"{max_conf:.6f}",
                "annotated_path": str(annotated_path.resolve()),
            }
        )
        all_predictions.append(
            {
                "image_path": str(image_path.resolve()),
                "annotated_path": str(annotated_path.resolve()),
                "num_detections": len(detections),
                "detections": detections,
            }
        )

    save_json(run_dir / "predictions.json", {"run_name": run_name, "predictions": all_predictions})
    write_summary_csv(run_dir / "summary.csv", summary_rows)

    payload = {
        "run_name": run_name,
        "weights": str(args.weights.resolve()),
        "input_dir": str(args.input_dir.resolve()),
        "output_dir": str(run_dir.resolve()),
        "num_images": len(summary_rows),
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
