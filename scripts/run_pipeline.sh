#!/bin/bash
# run_pipeline.sh — One-click execution untuk seluruh pipeline SafeWatch
# Usage: bash scripts/run_pipeline.sh

set -e  # Exit on error

echo "🚀 Starting SafeWatch ETL Pipeline..."
echo "======================================"

# 1. Setup environment
echo "📦 Checking dependencies..."
python -c "import pandas, numpy, cv2, yaml, streamlit" || {
    echo "❌ Missing dependencies. Please run: pip install -r requirements.txt"
    exit 1
}
echo "✅ Dependencies OK"

# 2. Create output directories
echo "📁 Preparing output directories..."
mkdir -p data/processed reports/figures

# 3. Run notebooks in order (jika menggunakan Jupyter)
echo "📓 Running Jupyter notebooks..."
# Option A: Execute via papermill (jika diinstall)
# papermill notebooks/01_data_assessing.ipynb data/processed/01_assessing_executed.ipynb
# papermill notebooks/02_data_cleaning.ipynb data/processed/02_cleaning_executed.ipynb
# papermill notebooks/03_eda_visualization.ipynb data/processed/03_eda_executed.ipynb

# Option B: Run via python -c (lebih portable)
echo "   → Step 1: Data Assessing"
python -c "
import sys
sys.path.append('.')
from src.data_loader import load_all_datasets
from config.paths import DATASETS
df = load_all_datasets(DATASETS)
df.to_csv('data/processed/assessing_master.csv', index=False)
print(f'   ✅ Saved: {len(df)} annotations')
"

echo "   → Step 2: Data Cleaning"
python -c "
import pandas as pd
from src.data_cleaner import DataCleaner
df = pd.read_csv('data/processed/assessing_master.csv')
cleaner = DataCleaner(df)
cleaned = (cleaner
    .remove_missing_images()
    .handle_background_images(strategy='flag')
    .remove_duplicates()
    .normalize_to_pixels()
    .flag_outliers()
    .get_cleaned_data(exclude_flags=['is_tiny', 'is_giant'])
)
cleaned.to_csv('data/processed/cleaned_master.csv', index=False)
print(f'   ✅ Saved: {len(cleaned)} cleaned annotations')
"

echo "   → Step 3: EDA & Visualization"
python -c "
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
from src.eda_utils import plot_class_distribution, plot_bbox_area, plot_spatial_distribution, generate_eda_summary
import json

df = pd.read_csv('data/processed/cleaned_master.csv')
df = df[df['class_name'] != 'background']  # Exclude background untuk EDA objek

# Generate plots
plot_class_distribution(df, save_path='reports/figures/01_class_distribution.png')
plot_bbox_area(df, save_path='reports/figures/02_bbox_area.png')
plot_spatial_distribution(df, save_path='reports/figures/03_spatial.png')

# Generate summary
summary = generate_eda_summary(pd.read_csv('data/processed/assessing_master.csv'))
with open('data/processed/eda_summary.json', 'w') as f:
    json.dump(summary, f, indent=2)
print('   ✅ EDA plots and summary saved')
"

# 4. Generate readiness report
echo "📋 Generating data readiness report..."
python scripts/export_ready.py

# 5. Summary
echo ""
echo "======================================"
echo "✅ Pipeline completed successfully!"
echo ""
echo "📁 Output files:"
echo "   • data/processed/cleaned_master.csv"
echo "   • data/processed/model_ready_manifest.csv"
echo "   • reports/figures/*.png"
echo "   • reports/data_dictionary.md"
echo ""
echo "🎨 Launch dashboard: streamlit run dashboard/app.py"
echo "📚 View reports: open reports/data_readiness_checklist.md"
echo ""