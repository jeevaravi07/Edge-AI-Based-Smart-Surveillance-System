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
