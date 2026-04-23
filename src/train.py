from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ultralytics import YOLO

from src.common import ensure_dir, load_json, merge_overrides, resolve_device, save_json, set_seed, utc_timestamp


STAGES = ["baseline_svhn", "pretrain_numberdet", "finetune_svhn"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, required=True, choices=STAGES)
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.json"))
    parser.add_argument("--output-root", type=Path, default=Path("experiments"))
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--device", type=str, default="auto")

    parser.add_argument("--svhn-yaml", type=Path, default=Path("data/processed/svhn_oneclass.yaml"))
    parser.add_argument("--numberdet-yaml", type=Path, default=Path("data/processed/numberdet_oneclass.yaml"))
    parser.add_argument("--base-weights", type=str, default="yolov8n.pt")
    parser.add_argument("--init-weights", type=Path, default=None)

    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--optimizer", type=str, default=None)
    parser.add_argument("--lr0", type=float, default=None)
    parser.add_argument("--lrf", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--fraction", type=float, default=None)
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--iou", type=float, default=None)
    parser.add_argument("--max-det", type=int, default=None)
    parser.add_argument("--no-val", action="store_true", help="Disable validation during training.")
    return parser.parse_args()


def resolve_data_yaml(stage: str, svhn_yaml: Path, numberdet_yaml: Path) -> Path:
    if stage in {"baseline_svhn", "finetune_svhn"}:
        return svhn_yaml
    return numberdet_yaml


def resolve_latest_pretrain_weights(output_root: Path) -> Path | None:
    if not output_root.exists():
        return None
    candidates = []
    for run_dir in output_root.iterdir():
        if not run_dir.is_dir():
            continue
        if not run_dir.name.startswith("pretrain_numberdet_"):
            continue
        best_path = run_dir / "weights" / "best.pt"
        if best_path.exists():
            candidates.append(best_path)
    if not candidates:
        return None
    candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return candidates[0]


def resolve_initial_weights(args: argparse.Namespace, stage: str) -> Path | str:
    if stage in {"baseline_svhn", "pretrain_numberdet"}:
        return args.base_weights

    if args.init_weights is not None:
        if args.init_weights.is_dir():
            candidate = args.init_weights / "weights" / "best.pt"
            if not candidate.exists():
                raise FileNotFoundError(f"Directory does not contain weights/best.pt: {args.init_weights}")
            return candidate
        if not args.init_weights.exists():
            raise FileNotFoundError(f"Init weights file does not exist: {args.init_weights}")
        return args.init_weights

    latest_pretrain = resolve_latest_pretrain_weights(args.output_root)
    if latest_pretrain is None:
        raise FileNotFoundError(
            "Could not auto-resolve pretrain checkpoint. "
            "Run pretrain_numberdet first or pass --init-weights."
        )
    return latest_pretrain


def build_train_kwargs(config: dict[str, Any], args: argparse.Namespace, stage: str, data_yaml: Path, run_name: str) -> dict[str, Any]:
    device = resolve_device(args.device)

    kwargs: dict[str, Any] = {
        "data": str(data_yaml),
        "project": str(args.output_root),
        "name": run_name,
        "device": device,
        "verbose": True,
        "save": True,
        "plots": True,
        "exist_ok": False,
    }

    optional_keys = [
        "epochs",
        "batch",
        "imgsz",
        "workers",
        "patience",
        "seed",
        "optimizer",
        "lr0",
        "lrf",
        "weight_decay",
        "cos_lr",
        "fraction",
        "conf",
        "iou",
        "max_det",
        "val",
    ]
    for key in optional_keys:
        if key in config and config[key] is not None:
            kwargs[key] = config[key]

    if stage == "finetune_svhn" and "epochs" in kwargs:
        kwargs["epochs"] = int(kwargs["epochs"])

    return kwargs


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_root)

    base_config = load_json(args.config)
    overrides = {
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "workers": args.workers,
        "patience": args.patience,
        "seed": args.seed,
        "optimizer": args.optimizer,
        "lr0": args.lr0,
        "lrf": args.lrf,
        "weight_decay": args.weight_decay,
        "fraction": args.fraction,
        "conf": args.conf,
        "iou": args.iou,
        "max_det": args.max_det,
        "val": False if args.no_val else None,
    }
    config = merge_overrides(base_config, overrides)
    if "seed" in config and config["seed"] is not None:
        set_seed(int(config["seed"]))

    data_yaml = resolve_data_yaml(args.stage, args.svhn_yaml, args.numberdet_yaml)
    if not data_yaml.exists():
        raise FileNotFoundError(f"Data YAML does not exist: {data_yaml}")

    init_weights = resolve_initial_weights(args, args.stage)
    run_name = args.run_name.strip() or f"{args.stage}_{utc_timestamp()}"

    train_kwargs = build_train_kwargs(config, args, args.stage, data_yaml, run_name)
    model = YOLO(str(init_weights))
    result = model.train(**train_kwargs)

    save_dir = Path(getattr(result, "save_dir", args.output_root / run_name))
    best_weights = save_dir / "weights" / "best.pt"
    last_weights = save_dir / "weights" / "last.pt"

    payload = {
        "stage": args.stage,
        "run_name": run_name,
        "save_dir": str(save_dir.resolve()),
        "weights_init": str(init_weights),
        "weights_best": str(best_weights.resolve()) if best_weights.exists() else str(best_weights),
        "weights_last": str(last_weights.resolve()) if last_weights.exists() else str(last_weights),
        "data_yaml": str(data_yaml.resolve()),
        "device": train_kwargs["device"],
        "config": config,
    }
    save_json(save_dir / "train_summary.json", payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
