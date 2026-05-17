"""
scripts/export_ready.py
========================
Generate model-ready manifest CSV dari data yang sudah di-clean.
Manifest berisi path gambar, kelas, dan metadata untuk training.
"""

from __future__ import annotations
import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

try:
    from config.paths import CLEAN_CSV, MANIFEST_CSV, FIGURES_DIR
except ImportError:
    CLEAN_CSV    = Path("data/processed/safewatch_clean.csv")
    MANIFEST_CSV = Path("data/processed/model_ready_manifest.csv")
    FIGURES_DIR  = Path("reports/figures")


def generate_manifest() -> None:
    if not CLEAN_CSV.exists():
        print(f"❌ File tidak ditemukan: {CLEAN_CSV}")
        print("   Jalankan pipeline terlebih dahulu.")
        sys.exit(1)

    df = pd.read_csv(CLEAN_CSV)
    print(f"📂 Loaded {len(df):,} baris dari {CLEAN_CSV.name}")

    # ── Bangun manifest ───────────────────────────────────────────────────────
    manifest = df[[
        "image_id", "image_path", "class_id", "class_name",
        "cx", "cy", "bbox_w", "bbox_h",
    ]].copy()

    # Metadata tambahan
    manifest["exported_at"] = datetime.now().isoformat()
    manifest["split"]       = _assign_split(manifest)

    manifest.to_csv(MANIFEST_CSV, index=False)
    print(f"✅ Manifest tersimpan ke: {MANIFEST_CSV}")
    print(f"   Total baris : {len(manifest):,}")
    print(f"   Train        : {(manifest['split']=='train').sum():,}")
    print(f"   Val          : {(manifest['split']=='val').sum():,}")
    print(f"   Test         : {(manifest['split']=='test').sum():,}")

    # ── Summary class ─────────────────────────────────────────────────────────
    print("\n📊 Distribusi kelas dalam manifest:")
    print(manifest["class_name"].value_counts().to_string())


def _assign_split(df: pd.DataFrame, train=0.7, val=0.15) -> pd.Series:
    """Stratified split berdasarkan image_id (reproducible)."""
    import numpy as np
    rng = np.random.default_rng(seed=42)
    image_ids = df["image_id"].unique()
    rng.shuffle(image_ids)
    n = len(image_ids)
    train_ids = set(image_ids[:int(n * train)])
    val_ids   = set(image_ids[int(n * train):int(n * (train + val))])

    def _label(img_id):
        if img_id in train_ids: return "train"
        if img_id in val_ids:   return "val"
        return "test"

    return df["image_id"].map(_label)


if __name__ == "__main__":
    generate_manifest()
