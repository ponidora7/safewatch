"""
dashboard/utils.py
==================
Helper functions untuk Streamlit dashboard.
"""

from __future__ import annotations
from pathlib import Path
from typing import Optional
import io

import pandas as pd
import streamlit as st

try:
    from config.paths import CLEAN_CSV
except ImportError:
    CLEAN_CSV = Path("data/processed/safewatch_clean.csv")


def load_data(uploaded_file=None) -> Optional[pd.DataFrame]:
    """Load data dari file upload atau dari CLEAN_CSV."""
    if uploaded_file is not None:
        try:
            return pd.read_csv(uploaded_file)
        except Exception as e:
            st.error(f"Gagal membaca file: {e}")
            return None

    if CLEAN_CSV.exists():
        try:
            return pd.read_csv(CLEAN_CSV)
        except Exception as e:
            st.error(f"Gagal membaca {CLEAN_CSV}: {e}")
            return None

    return None


def render_metric_cards(df: pd.DataFrame) -> None:
    """Tampilkan metric summary cards."""
    cols = st.columns(4)
    metrics = [
        ("📋 Total Anotasi",    f"{len(df):,}",                           ""),
        ("🖼 Gambar Unik",      f"{df['image_id'].nunique():,}",           ""),
        ("🏷 Jumlah Kelas",    f"{df['class_name'].nunique()}",            ""),
        ("📊 Avg Anotasi/Img", f"{len(df)/max(df['image_id'].nunique(),1):.1f}", ""),
    ]
    for col, (label, value, delta) in zip(cols, metrics):
        col.metric(label, value, delta if delta else None)


def color_class_map(class_names: list[str]) -> dict[str, str]:
    """Mapping kelas ke warna hex untuk visualisasi."""
    palette = ["#E74C3C","#3498DB","#2ECC71","#F39C12","#9B59B6",
               "#1ABC9C","#E67E22","#34495E","#E91E63","#00BCD4"]
    return {name: palette[i % len(palette)] for i, name in enumerate(class_names)}
