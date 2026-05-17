# run_cleaning.py
import sys
import pandas as pd
from pathlib import Path
import os

sys.path.insert(0, '.')
from src.data_cleaner import DataCleaner

print("📥 Loading assessing_master.csv...")
df = pd.read_csv('data/processed/assessing_master.csv', low_memory=False)

print(f"🔍 Kolom asli terdeteksi ({len(df.columns)}): {list(df.columns)}")

# 🔄 1. Mapping kolom ke format standar yang diharapkan DataCleaner
rename_map = {
    'cx': 'bbox_x_center',
    'cy': 'bbox_y_center',
    'bbox_w': 'bbox_width',
    'bbox_h': 'bbox_height',
}
# Hanya rename jika kolom sumber ada
df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns}, inplace=True)

# 🛡️ 2. Validasi kolom wajib
required = ['image_path', 'bbox_x_center', 'bbox_y_center', 'bbox_width', 'bbox_height', 'class_name']
missing = [c for c in required if c not in df.columns]
if missing:
    print(f"❌ Kolom wajib tidak ditemukan: {missing}")
    sys.exit(1)

# 🛡️ 3. Hitung img_exists dengan cara AMAN (hindari pandas ambiguity)
if 'img_exists' not in df.columns:
    print("⚠️ Kolom 'img_exists' tidak ditemukan. Memvalidasi keberadaan file gambar...")
    
    def check_exists_safe(path_val):
        if pd.isna(path_val):
            return False
        p_str = str(path_val).strip()
        if not p_str or p_str.lower() in ['nan', 'none', '']:
            return False
        return Path(p_str).exists()
        
    df['img_exists'] = df['image_path'].apply(check_exists_safe)
    valid_count = int(df['img_exists'].sum())
    print(f"✅ Validasi selesai: {valid_count}/{len(df)} file gambar valid ditemukan.")

# 🧹 4. Jalankan Pipeline Cleaning
print("\n🧹 Menjalankan DataCleaner pipeline...")
cleaner = DataCleaner(df)
cleaned = (cleaner
    .remove_missing_images()
    .handle_background_images(strategy='flag')
    .remove_duplicates()
    .normalize_to_pixels()
    .flag_outliers()
    .get_cleaned_data(exclude_flags=['is_tiny', 'is_giant'])
)

# 💾 Simpan output
cleaned.to_csv('data/processed/cleaned_master.csv', index=False)
print(f"\n✅ SUCCESS: Saved cleaned_master.csv → {len(cleaned)} annotations")
print(f"📊 Kolom output: {list(cleaned.columns)}")