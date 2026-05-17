"""
src/data_loader.py
==================
Parser untuk format anotasi YOLO (.txt) dan COCO (JSON).
Menghasilkan pandas DataFrame standar untuk pipeline selanjutnya.
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Optional, Dict

import pandas as pd
from tqdm import tqdm

try:
    from config.paths import (
        RAW_IMAGES_DIR, RAW_LABELS_YOLO_DIR, RAW_COCO_JSON, CLASS_NAMES
    )
except ImportError:
    RAW_IMAGES_DIR = RAW_LABELS_YOLO_DIR = RAW_COCO_JSON = None
    CLASS_NAMES = {}


# ─── YOLO Loader ─────────────────────────────────────────────────────────────

class YOLOLoader:
    """
    Membaca anotasi format YOLO.

    Setiap file .txt berisi baris: <class_id> <cx> <cy> <w> <h>
    (nilai relatif terhadap ukuran gambar, range 0–1).
    """

    def __init__(
        self,
        images_dir: Path = RAW_IMAGES_DIR,
        labels_dir: Path = RAW_LABELS_YOLO_DIR,
        class_names: dict[int, str] = CLASS_NAMES,
    ):
        self.images_dir  = Path(images_dir)
        self.labels_dir  = Path(labels_dir)
        self.class_names = class_names

    def load(self) -> pd.DataFrame:
        """Baca semua file label YOLO dan kembalikan DataFrame."""
        records: list[dict] = []

        label_files = sorted(self.labels_dir.glob("*.txt"))
        if not label_files:
            # Mengubah raise error menjadi warning agar tidak menghentikan loop load_all_datasets
            print(f"⚠️ Warning: Tidak ada file .txt di {self.labels_dir}")
            return pd.DataFrame()

        for lbl_path in tqdm(label_files, desc="Loading YOLO labels"):
            img_path = self._find_image(lbl_path.stem)
            with open(lbl_path, "r") as f:
                for line_no, line in enumerate(f, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) != 5:
                        continue  # baris malformed — ditangani DataCleaner
                    class_id, cx, cy, w, h = parts
                    records.append({
                        "dataset"    : self.images_dir.parent.parent.name if self.images_dir else "unknown",
                        "split"      : self.images_dir.parent.name if self.images_dir else "unknown",
                        "image_id"   : lbl_path.stem,
                        "image_path" : str(img_path) if img_path else None,
                        "label_path" : str(lbl_path),
                        "line_no"    : line_no,
                        "class_id"   : int(class_id),
                        "class_name" : self.class_names.get(int(class_id), "unknown"),
                        "cx"         : float(cx),
                        "cy"         : float(cy),
                        "bbox_w"     : float(w),
                        "bbox_h"     : float(h),
                        "format"     : "yolo",
                    })

        df = pd.DataFrame(records)
        return df

    def _find_image(self, stem: str) -> Optional[Path]:
        """Cari file gambar berdasarkan nama (tanpa ekstensi)."""
        for ext in [".jpg", ".jpeg", ".png", ".bmp"]:
            p = self.images_dir / f"{stem}{ext}"
            if p.exists():
                return p
        return None


# ─── COCO Loader ─────────────────────────────────────────────────────────────

class COCOLoader:
    """
    Membaca anotasi format COCO (JSON).

    Struktur JSON standar COCO: images, annotations, categories.
    """

    def __init__(
        self,
        coco_json: Path = RAW_COCO_JSON,
        images_dir: Path = RAW_IMAGES_DIR,
    ):
        self.coco_json  = Path(coco_json)
        self.images_dir = Path(images_dir)

    def load(self) -> pd.DataFrame:
        """Parse file COCO JSON dan kembalikan DataFrame."""
        if not self.coco_json.exists():
            print(f"⚠️ Warning: File tidak ditemukan: {self.coco_json}")
            return pd.DataFrame()

        with open(self.coco_json, "r") as f:
            coco = json.load(f)

        # Build lookup dicts
        img_lookup = {img["id"]: img for img in coco.get("images", [])}
        cat_lookup = {cat["id"]: cat["name"] for cat in coco.get("categories", [])}

        records: list[dict] = []
        for ann in tqdm(coco.get("annotations", []), desc="Loading COCO annotations"):
            img_info = img_lookup.get(ann["image_id"], {})
            x, y, w, h = ann.get("bbox", [None, None, None, None])
            records.append({
                "dataset"     : self.images_dir.parent.parent.name if self.images_dir else "unknown",
                "split"       : self.images_dir.parent.name if self.images_dir else "unknown",
                "image_id"    : ann["image_id"],
                "image_path"  : str(self.images_dir / img_info.get("file_name", "")),
                "ann_id"      : ann["id"],
                "class_id"    : ann["category_id"],
                "class_name"  : cat_lookup.get(ann["category_id"], "unknown"),
                "bbox_x"      : x,
                "bbox_y"      : y,
                "bbox_w"      : w,
                "bbox_h"      : h,
                "area"        : ann.get("area"),
                "iscrowd"     : ann.get("iscrowd", 0),
                "img_width"   : img_info.get("width"),
                "img_height"  : img_info.get("height"),
                "file_name"   : img_info.get("file_name"),
                "format"      : "coco",
            })

        return pd.DataFrame(records)


# ─── Global Dataset Loader Function ──────────────────────────────────────────

def load_all_datasets(datasets_config: Dict) -> pd.DataFrame:
    """
    Load dan gabungkan semua dataset berdasarkan konfigurasi menggunakan Loader Class.
    """
    all_dfs = []
    
    for name, config in datasets_config.items():
        print(f"📥 Loading {name}...")
        base_path = Path(config['path'])
        ann_type = config['annotation_type']
        
        for split in ['train', 'valid', 'test']:
            df_split = pd.DataFrame()
            
            if ann_type == 'yolo':
                # Sesuaikan dengan struktur folder YOLO: dataset/split/images dan dataset/split/labels
                loader = YOLOLoader(
                    images_dir=base_path / split / "images",
                    labels_dir=base_path / split / "labels",
                    class_names=config.get('class_names', CLASS_NAMES)
                )
                df_split = loader.load()
                
            elif ann_type == 'coco':
                # Sesuaikan dengan struktur folder COCO Anda (gambar langsung di dalam split folder)
                loader = COCOLoader(
                    coco_json=base_path / split / "_annotations.coco.json",
                    images_dir=base_path / split
                )
                df_split = loader.load()
            else:
                print(f"⚠️ Unknown annotation type: {ann_type}")
                continue
                
            if len(df_split) > 0:
                all_dfs.append(df_split)
                print(f"   ✓ {split}: {len(df_split)} annotations")
                
    if not all_dfs:
        print("❌ Tidak ada data yang berhasil di-load.")
        return pd.DataFrame()
        
    combined = pd.concat(all_dfs, ignore_index=True)
    
    # Menghitung unique gambar berdasarkan image_id / image_path yang tersedia
    unique_images = combined['image_id'].nunique() if 'image_id' in combined.columns else 0
    print(f"\n✅ Total: {len(combined)} annotations dari {unique_images} gambar unik")
    return combined
