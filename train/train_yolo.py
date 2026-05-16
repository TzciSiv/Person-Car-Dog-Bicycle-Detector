import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
import torch
from ultralytics import YOLO

import yaml

MIN_BYTES = 100_000
DEFAULT_MODEL = "yolo11m.pt"
LOCAL_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def resolve_model_weight(model_name: str) -> str:
    """Use a local checkpoint when available, otherwise let Ultralytics fetch it."""

    model_path = Path(model_name)
    if model_path.is_file():
        return str(model_path.resolve())

    repo_model = (LOCAL_MODELS_DIR / model_path.name).resolve()
    if repo_model.is_file():
        if repo_model.stat().st_size < MIN_BYTES:
            raise RuntimeError(
                f"Weight file is too small and may be incomplete: {repo_model}"
            )
        return str(repo_model)

    if model_path.suffix == ".pt" and not model_path.parent.name:
        return model_path.name

    raise FileNotFoundError(f"Model checkpoint not found: {model_name}")


def build_data_config(data_dir: Path) -> Path:
    """Create a temporary data config with the correct local dataset path."""

    yaml_path = data_dir / "data.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"data.yaml not found at {yaml_path}")

    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)

    cfg["path"] = str(data_dir)

    temp = NamedTemporaryFile(
        mode="w",
        suffix=".yaml",
        prefix="voc_train_",
        delete=False,
        encoding="utf-8",
    )
    with temp:
        yaml.safe_dump(cfg, temp, sort_keys=False)

    return Path(temp.name)


def main():
    ap = argparse.ArgumentParser(description="Fine-tune a YOLO detector on the VOC subset.")
    ap.add_argument("--data-dir", type=str, required=True, help="Folder with data.yaml, images/, labels/")
    ap.add_argument("--model", type=str, default=DEFAULT_MODEL, help="YOLO checkpoint to fine-tune. Defaults to yolo11m.pt. ")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=-1, help="Use -1 for Ultralytics auto-batch.")
    ap.add_argument("--device", type=str, default=None, help="Backwards-compatible alias for --device-name.")
    ap.add_argument("--device-name", type=str, default=None, help="GPU id for CUDA_VISIBLE_DEVICES, such as '0'.")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--project", type=str, default="runs")
    ap.add_argument("--name", type=str, default="voc_ft")
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--close-mosaic", type=int, default=15)
    ap.add_argument("--freeze", type=int, default=10, help="Freeze early layers for more stable fine-tuning.")
    args = ap.parse_args()

    data_dir = Path(args.data_dir).resolve()
    yaml_path = build_data_config(data_dir)
    model_weight = resolve_model_weight(args.model)
    if args.device_name is None:
        args.device_name = "0" if args.device in (None, "", "auto") else args.device

    # Restrict visible GPUs and set the target device
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if args.device_name == "cpu" else args.device_name

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Your model is running on {DEVICE}...\n")
    device = "0" if DEVICE.type == "cuda" else "cpu"

    print(f"[info] DATA_DIR = {data_dir}")
    print(f"[info] Using base model = {model_weight}")
    print(f"[info] Visible CUDA devices = {os.environ['CUDA_VISIBLE_DEVICES'] or 'none'}")

    model = YOLO(model_weight)

    results = model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        patience=args.patience,
        seed=args.seed,
        deterministic=True,
        pretrained=True,
        optimizer="auto",
        cos_lr=True,
        close_mosaic=args.close_mosaic,
        freeze=args.freeze,
        amp=True,
        cache="disk",
        plots=True,
        val=True,
    )

    print("[info] Training completed.")
    print("[info] Final metrics:")
    print(results)


if __name__ == "__main__":
    main()
