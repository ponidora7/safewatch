# test_load_data.py
import sys
from pathlib import Path

# Pastikan root project masuk sys.path
sys.path.insert(0, str(Path(__file__).parent))

print("🔍 Checking config import...")
try:
    from config.paths import DATASETS, BASE_DATA_DIR
    print("✅ config.paths imported successfully")
    print(f"📂 BASE_DATA_DIR: {BASE_DATA_DIR}")
    print(f"📦 DATASETS keys: {list(DATASETS.keys())}")
except Exception as e:
    print(f"❌ Config import failed: {e}")
    sys.exit(1)

print("\n🔍 Checking data_loader import...")
try:
    from src.data_loader import load_all_datasets
    print("✅ src.data_loader imported successfully")
except Exception as e:
    print(f"❌ data_loader import failed: {e}")
    sys.exit(1)

print("\n🚀 Running load_all_datasets...")
try:
    df = load_all_datasets(DATASETS)
    if not df.empty:
        print(f"\n✅ SUCCESS: Loaded {len(df)} annotations")
    else:
        print("\n⚠️ DataFrame kosong. Cek path dataset.")
except Exception as e:
    print(f"\n❌ Runtime error: {e}")