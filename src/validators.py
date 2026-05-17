"""
src/validators.py
=================
Data readiness checks sebelum data dikirim ke model atau dashboard.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List

import pandas as pd


@dataclass
class CheckResult:
    name    : str
    passed  : bool
    message : str


class DataReadinessChecker:
    """
    Validasi kesiapan data untuk tahap selanjutnya (modelling / dashboard).

    Penggunaan
    ----------
    checker = DataReadinessChecker(df)
    checker.run_all()
    checker.print_report()
    """

    def __init__(self, df: pd.DataFrame, min_samples_per_class: int = 50):
        self.df   = df
        self.min_samples = min_samples_per_class
        self.results: List[CheckResult] = []

    def run_all(self) -> bool:
        """Jalankan semua check. Return True jika semua lulus."""
        self.results.clear()
        self._check_not_empty()
        self._check_no_nulls_in_required()
        self._check_class_balance()
        self._check_bbox_validity()
        self._check_no_duplicates()
        return all(r.passed for r in self.results)

    def print_report(self) -> None:
        print("\n=== Data Readiness Report ===")
        for r in self.results:
            status = "✅ PASS" if r.passed else "❌ FAIL"
            print(f"  [{status}] {r.name}: {r.message}")
        overall = "READY" if all(r.passed for r in self.results) else "NOT READY"
        print(f"\n  Overall: {overall}")
        print("=" * 45)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([{
            "check"  : r.name,
            "passed" : r.passed,
            "message": r.message,
        } for r in self.results])

    # ── Checks ───────────────────────────────────────────────────────────────

    def _check_not_empty(self) -> None:
        passed = len(self.df) > 0
        self.results.append(CheckResult(
            "DataFrame tidak kosong", passed,
            f"{len(self.df)} baris" if passed else "DataFrame kosong!"
        ))

    def _check_no_nulls_in_required(self) -> None:
        required = ["image_id", "class_id", "class_name", "bbox_w", "bbox_h"]
        cols = [c for c in required if c in self.df.columns]
        null_counts = self.df[cols].isnull().sum()
        has_nulls = null_counts[null_counts > 0]
        passed = len(has_nulls) == 0
        msg = "Semua kolom wajib terisi" if passed else f"Null ditemukan: {has_nulls.to_dict()}"
        self.results.append(CheckResult("Tidak ada null di kolom wajib", passed, msg))

    def _check_class_balance(self) -> None:
        if "class_name" not in self.df.columns:
            self.results.append(CheckResult("Keseimbangan kelas", False, "Kolom class_name tidak ada"))
            return
        counts = self.df["class_name"].value_counts()
        under  = counts[counts < self.min_samples]
        passed = len(under) == 0
        msg = "Semua kelas ≥ minimum sampel" if passed \
              else f"Kelas dengan sampel kurang: {under.to_dict()}"
        self.results.append(CheckResult(
            f"Setiap kelas ≥ {self.min_samples} sampel", passed, msg))

    def _check_bbox_validity(self) -> None:
        if "cx" in self.df.columns:  # YOLO
            invalid = ((self.df[["cx","cy","bbox_w","bbox_h"]] < 0) |
                       (self.df[["cx","cy","bbox_w","bbox_h"]] > 1)).any(axis=1).sum()
        elif "area" in self.df.columns:  # COCO
            invalid = (self.df["area"] <= 0).sum()
        else:
            invalid = 0
        passed = int(invalid) == 0
        self.results.append(CheckResult(
            "BBox valid", passed,
            "Semua bbox valid" if passed else f"{invalid} bbox tidak valid"
        ))

    def _check_no_duplicates(self) -> None:
        subset = ["image_id", "class_id", "cx", "cy"] if "cx" in self.df.columns \
                 else ["image_id", "ann_id"] if "ann_id" in self.df.columns \
                 else ["image_id", "class_id"]
        dupes  = self.df.duplicated(subset=[c for c in subset if c in self.df.columns]).sum()
        passed = int(dupes) == 0
        self.results.append(CheckResult(
            "Tidak ada duplikat", passed,
            "Tidak ada duplikat" if passed else f"{dupes} baris duplikat"
        ))
