# run_eda.py
import sys
import pandas as pd
import matplotlib
matplotlib.use('Agg') # Headless mode untuk eksekusi script
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json

sys.path.insert(0, '.')
from src.eda_utils import plot_class_distribution, plot_bbox_area, plot_spatial_distribution, generate_eda_summary, setup_plotting

print("🔍 Starting EDA Pipeline...")
df = pd.read_csv('data/processed/cleaned_master.csv', low_memory=False)

# Analisis hanya pada objek (exclude background)
df_obj = df[df['class_name'] != 'background'].copy()
print(f"📊 Menganalisis {len(df_obj):,} anotasi objek dari {df_obj['image_path'].nunique():,} gambar")

# Setup style konsisten
setup_plotting()
out_dir = Path('reports/figures')
out_dir.mkdir(parents=True, exist_ok=True)

# 1. Distribusi Kelas per Dataset
print("📈 Generating Class Distribution...")
plot_class_distribution(df_obj, groupby='dataset', save_path=str(out_dir / '01_class_distribution.png'))

# 2. Area Bounding Box
print("📈 Generating BBox Area...")
plot_bbox_area(df_obj, by='dataset', save_path=str(out_dir / '02_bbox_area.png'))

# 3. Distribusi Spasial
print("📈 Generating Spatial Distribution...")
plot_spatial_distribution(df_obj, color_by='dataset', save_path=str(out_dir / '03_spatial_distribution.png'))

# 4. Aspect Ratio (Tambahan untuk kedalaman EDA)
plt.figure(figsize=(10, 5))
sns.histplot(data=df_obj, x='aspect_ratio', bins=60, kde=True, color='teal')
plt.axvline(x=1.0, color='red', linestyle='--', alpha=0.7, label='Square (AR=1.0)')
plt.title('Aspect Ratio Distribution of Detected Objects')
plt.xlabel('Width / Height')
plt.legend()
plt.tight_layout()
plt.savefig(out_dir / '04_aspect_ratio.png', dpi=300)
plt.close()
print("💾 Saved: 04_aspect_ratio.png")

# Generate & Simpan Summary JSON
summary = generate_eda_summary(df)
with open('data/processed/eda_summary.json', 'w') as f:
    json.dump(summary, f, indent=2)
print(f"💾 Saved: data/processed/eda_summary.json")

print("\n📊 QUICK INSIGHTS:")
print(f"• Kelas dominan: {df_obj['class_name'].value_counts().idxmax()} ({df_obj['class_name'].value_counts().max():,})")
print(f"• Median BBox Area: {df_obj['bbox_area_norm'].median():.4f}")
print(f"• Tiny BBoxes (<10px): {df['is_tiny'].sum():,} | Giant (>90%): {df['is_giant'].sum():,}")
print("\n✅ EDA Complete! Visualisasi tersimpan di reports/figures/")