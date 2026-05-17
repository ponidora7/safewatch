"""
tests/test_cleaning_rules.py
=============================
Unit tests untuk DataCleaner dan DataReadinessChecker.
"""

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
import pytest

from src.data_cleaner import DataCleaner
from src.validators import DataReadinessChecker


# ── Fixtures ──────────────────────────────────────────────────────────────────

def make_yolo_df(**overrides) -> pd.DataFrame:
    """Buat DataFrame YOLO yang valid sebagai base."""
    base = {
        "image_id"  : [f"img_{i}" for i in range(10)],
        "class_id"  : [0, 1, 2, 3, 4, 0, 1, 2, 3, 4],
        "class_name": ["person","helmet","vest","no_helmet","no_vest"] * 2,
        "cx"        : np.random.uniform(0.1, 0.9, 10).tolist(),
        "cy"        : np.random.uniform(0.1, 0.9, 10).tolist(),
        "bbox_w"    : np.random.uniform(0.05, 0.3, 10).tolist(),
        "bbox_h"    : np.random.uniform(0.05, 0.3, 10).tolist(),
        "format"    : ["yolo"] * 10,
    }
    base.update(overrides)
    return pd.DataFrame(base)


# ── DataCleaner Tests ────────────────────────────────────────────────────────

class TestDataCleaner:

    def test_clean_valid_data_unchanged(self):
        df = make_yolo_df()
        cleaner = DataCleaner(df, format="yolo")
        result = cleaner.run()
        assert len(result) == len(df)

    def test_drops_duplicates(self):
        df = make_yolo_df()
        df_with_dupes = pd.concat([df, df.iloc[:3]], ignore_index=True)
        cleaner = DataCleaner(df_with_dupes, format="yolo")
        result = cleaner.run()
        assert len(result) == len(df)

    def test_drops_out_of_range_bbox(self):
        df = make_yolo_df()
        # Inject baris dengan bbox di luar [0, 1]
        bad_row = df.iloc[0].copy()
        bad_row["cx"] = 1.5
        df = pd.concat([df, pd.DataFrame([bad_row])], ignore_index=True)
        cleaner = DataCleaner(df, format="yolo")
        result = cleaner.run()
        assert (result["cx"] <= 1).all()

    def test_report_contains_expected_keys(self):
        df = make_yolo_df()
        cleaner = DataCleaner(df, format="yolo")
        cleaner.run()
        report = cleaner.get_report()
        assert "total_raw" in report
        assert "total_clean" in report


# ── DataReadinessChecker Tests ────────────────────────────────────────────────

class TestDataReadinessChecker:

    def test_passes_on_clean_data(self):
        df = make_yolo_df()
        # Tambahkan lebih banyak sampel per kelas
        df = pd.concat([df] * 10, ignore_index=True)
        checker = DataReadinessChecker(df, min_samples_per_class=50)
        result = checker.run_all()
        assert result is True

    def test_fails_on_empty_df(self):
        df = pd.DataFrame()
        checker = DataReadinessChecker(df)
        checker.run_all()
        empty_check = next(r for r in checker.results if "kosong" in r.name or "tidak kosong" in r.name.lower())
        assert not empty_check.passed

    def test_to_dataframe_returns_correct_structure(self):
        df = make_yolo_df()
        checker = DataReadinessChecker(df)
        checker.run_all()
        report_df = checker.to_dataframe()
        assert set(report_df.columns) == {"check", "passed", "message"}
