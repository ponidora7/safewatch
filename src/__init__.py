"""
Module untuk loading dan parsing annotations dari berbagai format.
Support: YOLOv8 TXT dan COCO JSON.
"""
import os
import glob
import json
import pandas as pd
import yaml
import cv2
from pathlib import Path
from typing import Dict, List, Optional


def load_yolo_annotations(
    dataset_path: Path, 
    split: str = "train",
    class_mapping: Optional[Dict[int, str]] = None
) -> pd.DataFrame:
    """
    Parse YOLOv8 .txt annotations ke DataFrame terstruktur.
    """
    yaml_path = dataset_path / "data.yaml"
    if class_mapping is None and yaml_path.exists():
        with open(yaml_path, 'r') as f:
            data_yaml = yaml.safe_load(f)
        class_mapping = data_yaml.get('names', {})
    
    img_dir = dataset_path / split / "images"
    label_dir = dataset_path / split / "labels"
    
    if not label_dir.exists():
        print(f"⚠️ Warning: Label directory tidak ditemukan: {label_dir}")
        return pd.DataFrame()
    
    records = []
    # Gunakan Path object parsing alih-alih string replace global agar aman di Windows
    label_files = list(label_dir.glob("*.txt"))
    
    for label_file in label_files:
        img_name_stem = label_file.stem
        img_path = None
        
        # Cari file gambar yang sesuai di folder images
        for ext in [".jpg", ".jpeg", ".png"]:
            potential_img = img_dir / f"{img_name_stem}{ext}"
            if potential_img.exists():
                img_path = potential_img
                break
        
        img_w, img_h = 0, 0
        img_exists = False
        if img_path and img_path.exists():
            img = cv2.imread(str(img_path))
            if img is not None:
                img_h, img_w = img.shape[:2]
                img_exists = True
        
        with open(label_file, 'r') as f:
            lines = [l.strip() for l in f.readlines() if l.strip()]
        
        if len(lines) == 0:
            records.append({
                "dataset": dataset_path.name,
                "split": split,
                "image_path": str(img_path) if img_path else None,
                "label_path": str(label_file),
                "img_exists": img_exists,
                "img_width": img_w,
                "img_height": img_h,
                "class_id": None,
                "class_name": "background",
                "bbox_x_center": None,
                "bbox_y_center": None,
                "bbox_width": None,
                "bbox_height": None,
                "annotation_count": 0
            })
            continue
        
        for line in lines:
            parts = line.split()
            if len(parts) < 5:
                continue
            
            try:
                cid = int(parts[0])
                records.append({
                    "dataset": dataset_path.name,
                    "split": split,
                    "image_path": str(img_path) if img_path else None,
                    "label_path": str(label_file),
                    "img_exists": img_exists,
                    "img_width": img_w,
                    "img_height": img_h,
                    "class_id": cid,
                    "class_name": class_mapping.get(cid, f"class_{cid}") if class_mapping else f"class_{cid}",
                    "bbox_x_center": float(parts[1]),
                    "bbox_y_center": float(parts[2]),
                    "bbox_width": float(parts[3]),
                    "bbox_height": float(parts[4]),
                    "annotation_count": len(lines)
                })
            except (ValueError, IndexError) as e:
                print(f"⚠️ Error parsing {label_file}: {e}")
                continue
    
    return pd.DataFrame(records)


def load_coco_annotations(
    dataset_path: Path,
    split: str = "train"
) -> pd.DataFrame:
    """
    Parse COCO JSON annotations ke DataFrame terstruktur sesuai struktur baru.
    """
    # Sesuai dengan folder firedetection Anda: firedetection -> train -> _annotations.coco.json
    json_path = dataset_path / split / "_annotations.coco.json"
    if not json_path.exists():
        print(f"⚠️ Warning: COCO JSON tidak ditemukan: {json_path}")
        return pd.DataFrame()
    
    with open(json_path, 'r') as f:
        coco_data = json.load(f)
    
    img_lookup = {img['id']: img for img in coco_data['images']}
    cat_lookup = {cat['id']: cat['name'] for cat in coco_data['categories']}
    
    records = []
    for ann in coco_data['annotations']:
        img_info = img_lookup.get(ann['image_id'], {})
        file_name = img_info.get('file_name', '')
        
        # Sesuai target struktur Anda: gambar berada langsung di root split folder untuk COCO
        image_path = dataset_path / split / file_name
        
        img_w = img_info.get('width', 1)
        img_h = img_info.get('height', 1)
        
        # Mengantisipasi jika nilai pembagi 0
        img_w = 1 if img_w == 0 else img_w
        img_h = 1 if img_h == 0 else img_h
        
        bbox = ann.get('bbox', [0, 0, 0, 0])
        
        records.append({
            "dataset": dataset_path.name,
            "split": split,
            "image_path": str(image_path),
            "img_exists": None,  
            "img_width": img_info.get('width', 0),
            "img_height": img_info.get('height', 0),
            "class_id": ann['category_id'],
            "class_name": cat_lookup.get(ann['category_id'], f"class_{ann['category_id']}"),
            "bbox_x_center": (bbox[0] + bbox[2]/2) / img_w,
            "bbox_y_center": (bbox[1] + bbox[3]/2) / img_h,
            "bbox_width": bbox[2] / img_w,
            "bbox_height": bbox[3] / img_h,
            "bbox_area": ann.get('area', 0),
            "segmentation": ann.get('segmentation', None),
            "is_crowd": ann.get('iscrowd', 0),
            "annotation_id": ann['id']
        })
    
    df = pd.DataFrame(records)
    
    if len(df) > 0:
        df['img_exists'] = df['image_path'].apply(lambda p: Path(p).exists() if pd.notna(p) else False)
    
    return df


def load_all_datasets(datasets_config: Dict) -> pd.DataFrame:
    """
    Load dan gabungkan semua dataset berdasarkan konfigurasi.
    """
    all_dfs = []
    
    for name, config in datasets_config.items():
        print(f"📥 Loading {name}...")
        path = Path(config['path'])
        ann_type = config['annotation_type']
        
        for split in ['train', 'valid', 'test']:
            if ann_type == 'yolo':
                df_split = load_yolo_annotations(path, split)
            elif ann_type == 'coco':
                df_split = load_coco_annotations(path, split)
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
    print(f"\n✅ Total: {len(combined)} annotations dari {combined['image_path'].nunique()} gambar unik")
    return combined
