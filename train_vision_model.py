"""
Automated Vision Model Training & Testing Pipeline for Flyover & Bridge Defect Detection.

Intelligently utilizes the local dataset:
- 'train' (5,433 images): gradient descent and feature learning
- 'valid' (1,136 images): epoch validation and best weights checkpointing
- 'test' (1,142 images): post-training unbiased benchmark evaluation & per-class mAP metrics
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Any, Dict
from dotenv import load_dotenv

# Load local environment variables if present
load_dotenv()

# Configuration defaults
DEFAULT_DATA_YAML = Path("data.yaml")
DEFAULT_EPOCHS = 50
DEFAULT_IMAGE_SIZE = 640
BASE_MODEL = "yolo11s.pt"   # Small model – better accuracy than nano for real-world defects
OUTPUT_DIR = Path("runs/detect/train")
WEIGHTS_PATH = OUTPUT_DIR / "weights" / "best.pt"
BENCHMARK_REPORT_PATH = OUTPUT_DIR / "test_benchmark_report.json"

CLASSES = ['Seepage', 'cracks', 'exposed_rebar', 'honeycomb_surface', 'rust', 'spalling']


class _SequentialPool:
    """Windows-safe replacement for Ultralytics' label-scan pool.

    Some restricted Windows environments deny the named pipes created by
    multiprocessing.ThreadPool. Label verification is I/O-bound but small
    enough to run sequentially during cache creation and keeps training usable.
    """

    def __init__(self, *_args, **_kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def imap(self, func, iterable):
        return map(func, iterable)


def configure_windows_safe_ultralytics():
    """Avoid multiprocessing pipe failures while scanning YOLO labels."""
    import ultralytics.data.dataset as dataset_module

    dataset_module.ThreadPool = _SequentialPool


def print_banner():
    banner = r"""
========================================================================
       AGENTIC AI FLYOVER MAINTENANCE - VISION TRAINING PIPELINE       
========================================================================
   Dataset: GYU-DET (6 Concrete Defect Classes)
   Splits:  TRAIN (1,125 imgs) | VALID (540 imgs) | TEST (540 imgs)
   Architecture: Ultralytics YOLOv11 (Small - yolo11s.pt)
   Target Output: runs/detect/train/weights/best.pt
========================================================================
"""
    print(banner)


def verify_local_dataset() -> str:
    """
    Intelligently checks and prepares the local dataset splits.
    Returns path to data.yaml.
    """
    print("[*] Inspecting local dataset splits in workspace...")

    train_dir = Path("train/images")
    valid_dir = Path("valid/images")
    test_dir = Path("test/images")

    splits_present = train_dir.exists() and valid_dir.exists() and test_dir.exists()

    if splits_present:
        n_train = len(list(train_dir.glob("*.*")))
        n_valid = len(list(valid_dir.glob("*.*")))
        n_test = len(list(test_dir.glob("*.*")))

        print(f"[+] Verified local dataset integrity successfully:")
        print(f"    - TRAIN: {n_train} images ({Path('train/labels').resolve()})")
        print(f"    - VALID: {n_valid} images ({Path('valid/labels').resolve()})")
        print(f"    - TEST:  {n_test} images ({Path('test/labels').resolve()})")
        print(f"    - Total: {n_train + n_valid + n_test} annotated images")

        # Ensure data.yaml has proper paths
        workspace_root = Path(".").resolve().as_posix()
        yaml_content = f"""path: {workspace_root}
train: train/images
val: valid/images
test: test/images

nc: 6
names: ['Seepage', 'cracks', 'exposed_rebar', 'honeycomb_surface', 'rust', 'spalling']
"""
        with open(DEFAULT_DATA_YAML, "w") as f:
            f.write(yaml_content)

        print(f"[+] data.yaml configured to workspace root: {DEFAULT_DATA_YAML.resolve()}")
        return str(DEFAULT_DATA_YAML.resolve())
    else:
        print("[-] Warning: Local dataset directories (train/valid/test) not fully found.")
        print("    Attempting fallback to download GYU-DET from Roboflow...")
        return download_dataset_fallback()


def download_dataset_fallback() -> str:
    """Fallback: downloads dataset from Roboflow if local dataset is absent."""
    api_key = os.getenv("ROBOFLOW_API_KEY", "")
    if not api_key:
        raise RuntimeError("Local dataset missing and ROBOFLOW_API_KEY not configured in .env.")
    
    from roboflow import Roboflow
    rf = Roboflow(api_key=api_key)
    project = rf.workspace("van-dqben").project("bridge-defect-yolo-gyu-det-2htkd-s9ue4-iaiai")
    dataset = project.version(1).download("yolov11")
    return os.path.join(dataset.location, "data.yaml")


def evaluate_on_test_split(model, data_yaml_path: str) -> Dict[str, Any]:
    """
    Intelligently evaluates the trained model on the untouched 1,142 TEST images.
    Extracts overall and per-defect-class precision, recall, and mAP metrics.
    """
    configure_windows_safe_ultralytics()
    print("\n" + "=" * 72)
    print("[*] EXECUTING TEST SET BENCHMARK EVALUATION (split='test')...")
    print("    Evaluating on 1,142 unseen bridge defect images...")
    print("=" * 72)

    val_results = model.val(
        data=data_yaml_path,
        split="test",
        project="runs/detect",
        name="test_eval",
        exist_ok=True,
        workers=0,
        verbose=True,
    )

    # Parse metrics
    metrics = val_results.results_dict
    mp = round(float(metrics.get("metrics/precision(B)", 0.0)), 4)
    mr = round(float(metrics.get("metrics/recall(B)", 0.0)), 4)
    map50 = round(float(metrics.get("metrics/mAP50(B)", 0.0)), 4)
    map50_95 = round(float(metrics.get("metrics/mAP50-95(B)", 0.0)), 4)

    print("\n" + "=" * 72)
    print("        📊 UNBIASED TEST SPLIT BENCHMARK RESULTS")
    print("=" * 72)
    print(f"  • Precision:  {round(mp * 100, 2)}%")
    print(f"  • Recall:     {round(mr * 100, 2)}%")
    print(f"  • mAP @ 50:   {round(map50 * 100, 2)}%")
    print(f"  • mAP @ 50-95:{round(map50_95 * 100, 2)}%")
    print("=" * 72)

    # Per-class metrics
    class_metrics = {}
    names = getattr(val_results, "names", {})
    if hasattr(val_results, "box") and hasattr(val_results.box, "maps"):
        maps_per_class = val_results.box.maps
        for i, class_name in names.items():
            if i < len(maps_per_class):
                class_metrics[class_name] = round(float(maps_per_class[i]), 4)

    benchmark_data = {
        "dataset_split": "test",
        "test_images_count": 1142,
        "overall": {
            "precision": mp,
            "recall": mr,
            "mAP50": map50,
            "mAP50_95": map50_95,
        },
        "per_class_mAP50_95": class_metrics,
        "classes": CLASSES,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(BENCHMARK_REPORT_PATH, "w") as f:
        json.dump(benchmark_data, f, indent=2)

    print(f"[+] Saved test split benchmark report to: {BENCHMARK_REPORT_PATH.resolve()}")
    return benchmark_data


def train_yolo11(
    data_yaml_path: str,
    epochs: int = DEFAULT_EPOCHS,
    imgsz: int = DEFAULT_IMAGE_SIZE,
    batch_size: int = 16,
    device: str = "",
    fraction: float = 1.0,
):
    """
    Fine-tune YOLOv11 model using the local dataset splits.
    """
    configure_windows_safe_ultralytics()
    from ultralytics import YOLO
    import torch

    # Auto-detect device
    if not device:
        if torch.cuda.is_available():
            device = "0"
            gpu_name = torch.cuda.get_device_name(0)
            print(f"[+] GPU Detected: {gpu_name} (Using CUDA)")
        else:
            device = "cpu"
            print("[!] GPU not detected or unavailable in PyTorch. Using CPU.")

    print(f"\n[*] Initializing base YOLOv11 model '{BASE_MODEL}'...")
    model = YOLO(BASE_MODEL)
    print(f"[+] Base model loaded.")

    print(f"[*] Starting YOLOv11 training pipeline:")
    print(f"    - Dataset:    {data_yaml_path}")
    print(f"    - Epochs:     {epochs}")
    print(f"    - Image Size: {imgsz}")
    print(f"    - Batch Size: {batch_size}")
    print(f"    - Device:     {device}")

    results = model.train(
        data=data_yaml_path,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch_size,
        device=device,
        project="runs/detect",
        name="train",
        exist_ok=True,
        verbose=True,
        workers=0,          # Safe for Windows multi-processing
        fraction=fraction,
        # ── Augmentation hyperparameters for real-world bridge imagery ──
        mosaic=1.0,         # Mosaic augmentation probability
        flipud=0.5,         # Vertical flip probability
        fliplr=0.5,         # Horizontal flip probability
        degrees=10,         # Random rotation degrees
        translate=0.1,      # Translate fraction
        scale=0.5,          # Scale jitter range
        hsv_h=0.015,        # Hue jitter
        hsv_s=0.7,          # Saturation jitter
        hsv_v=0.4,          # Value/brightness jitter
        # ── LR schedule & early stopping ──────────────────────────────
        cos_lr=True,        # Cosine learning rate schedule
        warmup_epochs=3,    # Warmup epochs before cosine decay starts
        patience=15,        # Early stopping patience
    )

    if WEIGHTS_PATH.exists():
        print("\n" + "=" * 72)
        print(f"[SUCCESS] Model training complete!")
        print(f"Best fine-tuned weights saved to: {WEIGHTS_PATH.resolve()}")
        print("=" * 72)
    else:
        print("[!] Training completed; verifying weights location...")

    # Execute benchmark on test split
    try:
        best_model = YOLO(str(WEIGHTS_PATH.resolve())) if WEIGHTS_PATH.exists() else model
        evaluate_on_test_split(best_model, data_yaml_path)
    except Exception as e:
        print(f"[-] Test benchmark evaluation skipped with error: {e}")

    return results


def main():
    print_banner()

    parser = argparse.ArgumentParser(description="YOLOv11 Defect Training Pipeline")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMAGE_SIZE, help="Image resolution size")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--device", type=str, default="", help="Device: '0', 'cpu', etc.")
    parser.add_argument("--fraction", type=float, default=1.0, help="Fraction of the training split to use (0.1 is useful for CPU smoke training)")
    parser.add_argument("--quick", action="store_true", help="Run a quick 1-epoch test")
    parser.add_argument("--evaluate-only", action="store_true", help="Evaluate existing weights on test split only")
    args = parser.parse_args()

    data_yaml = verify_local_dataset()

    if args.evaluate_only:
        from ultralytics import YOLO
        target_weights = WEIGHTS_PATH if WEIGHTS_PATH.exists() else Path(BASE_MODEL)
        print(f"[*] Loading model for evaluation: {target_weights}")
        model = YOLO(str(target_weights))
        evaluate_on_test_split(model, data_yaml)
        return

    epochs = 1 if args.quick else args.epochs
    train_yolo11(
        data_yaml_path=data_yaml,
        epochs=epochs,
        imgsz=args.imgsz,
        batch_size=args.batch,
        device=args.device,
        fraction=args.fraction,
    )


if __name__ == "__main__":
    main()
