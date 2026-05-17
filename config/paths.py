# config/paths.py
from pathlib import Path
import os

# Root project & directory paths
PROJECT_ROOT = Path(__file__).parent.parent
BASE_DATA_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Pastikan folder output ada
for d in [OUTPUT_DIR, REPORTS_DIR, FIGURES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ✅ VARIABEL INI YANG SEBELUMNYA TIDAK TERIMPORT
DATASETS = {
    "fall_detection": {
        "path": BASE_DATA_DIR / "falldetection",
        "annotation_type": "yolo"
    },
    "smoke_fire": {
        "path": BASE_DATA_DIR / "firedetection",
        "annotation_type": "coco",
        "coco_json": "_annotations.coco.json"
    },
    "person_detection": {
        "path": BASE_DATA_DIR / "persondetection",
        "annotation_type": "yolo"
    }
}

# Plot config
PLOT_CONFIG = {
    "style": "darkgrid", 
    "palette": "viridis",
    "dpi": 300,
    "figsize": (12, 6)
}