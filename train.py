import shutil
from pathlib import Path
import torch
from ultralytics import YOLO

MODEL_NAME = "yolov8n.pt"
PRETRAINED_BACKUP = Path("yolov8n_pretrained.pt")
OUTPUT_MODEL_PATH = Path(MODEL_NAME)
USE_COCO_SUBSET = False
CUSTOM_DATA_YAML = "dataset/data.yaml"
COCO_TARGET_CLASSES = [0, 15, 16, 19]

PROJECT_DIR = "runs/detect"
RUN_NAME = "warehouse_yolov8n"


def get_base_weights() -> str:
    """Back up original pretrained yolov8n.pt once before overwriting it."""
    if not PRETRAINED_BACKUP.exists():
        if OUTPUT_MODEL_PATH.exists():
            shutil.copy2(OUTPUT_MODEL_PATH, PRETRAINED_BACKUP)
            print(f"[BACKUP] Saved original weights to {PRETRAINED_BACKUP}")
        else:
            print(f"[DOWNLOAD] Fetching pretrained {MODEL_NAME}...")
            YOLO(MODEL_NAME)
            if OUTPUT_MODEL_PATH.exists():
                shutil.copy2(OUTPUT_MODEL_PATH, PRETRAINED_BACKUP)
                print(f"[BACKUP] Saved downloaded weights to {PRETRAINED_BACKUP}")

    return str(PRETRAINED_BACKUP) if PRETRAINED_BACKUP.exists() else MODEL_NAME


def train_model():
    use_cuda = torch.cuda.is_available()
    device = 0 if use_cuda else "cpu"

    if USE_COCO_SUBSET:
        data_yaml = "coco.yaml"
    else:
        if not Path(CUSTOM_DATA_YAML).exists():
            raise FileNotFoundError(
                f"Dataset config not found: {CUSTOM_DATA_YAML}\n"
                "Create dataset/data.yaml or set USE_COCO_SUBSET = True in train.py."
            )
        data_yaml = CUSTOM_DATA_YAML

    base_weights = get_base_weights()
    print(f"[TRAIN] Loading base weights: {base_weights} | Device: {device}")
    model = YOLO(base_weights)

    train_kwargs = {
        "data": data_yaml,
        "epochs": 100 if use_cuda else 20,
        "imgsz": 640 if use_cuda else 320,
        "batch": 16 if use_cuda else 8,
        "patience": 20,
        "workers": 4 if use_cuda else 0,  
        "device": device,
        "project": PROJECT_DIR,
        "name": RUN_NAME,
        "exist_ok": True,
        "save": True,
    }

    if USE_COCO_SUBSET:
        train_kwargs["classes"] = COCO_TARGET_CLASSES

    results = model.train(**train_kwargs)

    save_dir = Path(results.save_dir)
    best_weights = save_dir / "weights" / "best.pt"
    if not best_weights.exists():
        best_weights = save_dir / "weights" / "last.pt"
    if not best_weights.exists():
        raise FileNotFoundError(f"No trained weights found in {save_dir / 'weights'}")
    best_model = YOLO(str(best_weights))
    val_kwargs = {
        "data": data_yaml,
        "imgsz": train_kwargs["imgsz"],
        "device": device,
    }
    if USE_COCO_SUBSET:
        val_kwargs["classes"] = COCO_TARGET_CLASSES

    metrics = best_model.val(**val_kwargs)
    print(f"[VAL] mAP50: {metrics.box.map50:.4f} | mAP50-95: {metrics.box.map:.4f}")
    print(f"[MODEL] Trained classes: {best_model.names}")

    shutil.copy2(best_weights, OUTPUT_MODEL_PATH)
    print(f"[DONE] Saved best trained model to: {OUTPUT_MODEL_PATH.resolve()}")


if __name__ == "__main__":
    train_model()
