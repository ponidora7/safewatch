"""
dashboard/app.py
================
Streamlit dashboard utama untuk SafeWatch ETL Pipeline.
Jalankan: streamlit run dashboard/app.py
"""

import sys
from pathlib import Path

# Pastikan root proyek ada di sys.path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st
import pandas as pd

from dashboard.utils import load_data, render_metric_cards, color_class_map

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title  = "SafeWatch — Data Dashboard",
    page_icon   = "🦺",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/hard-hat.png", width=80)
    st.title("SafeWatch ETL")
    st.markdown("---")

    data_source = st.radio(
        "Pilih sumber data",
        ["Processed (clean)", "Upload file CSV"],
        index=0,
    )

    if data_source == "Upload file CSV":
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
    else:
        uploaded = None

    st.markdown("---")
    st.caption("v1.0 — SafeWatch ETL Pipeline")

# ── Load data ─────────────────────────────────────────────────────────────────
df = load_data(uploaded)

if df is None or df.empty:
    st.warning("⚠️ Data belum tersedia. Jalankan pipeline terlebih dahulu atau upload CSV.")
    st.stop()

# ── Filter sidebar ────────────────────────────────────────────────────────────
with st.sidebar:
    st.subheader("🔽 Filter Data")
    classes = ["Semua"] + sorted(df["class_name"].unique().tolist())
    sel_class = st.selectbox("Kelas", classes)
    if sel_class != "Semua":
        df = df[df["class_name"] == sel_class]

# ── Header ────────────────────────────────────────────────────────────────────
st.title("🦺 SafeWatch — Data Readiness Dashboard")
st.markdown("Eksplorasi & validasi kualitas dataset anotasi computer vision.")
st.markdown("---")

# ── Metrics ───────────────────────────────────────────────────────────────────
render_metric_cards(df)
st.markdown("---")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📊 Distribusi", "📍 Spasial", "🗂 Data"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Distribusi Kelas")
        class_counts = df["class_name"].value_counts().reset_index()
        class_counts.columns = ["Kelas", "Jumlah"]
        st.bar_chart(class_counts.set_index("Kelas"))

    with col2:
        st.subheader("Anotasi per Gambar")
        ann_per_img = df.groupby("image_id").size().reset_index(name="count")
        st.bar_chart(ann_per_img["count"].value_counts().sort_index())

with tab2:
    if "cx" in df.columns and "cy" in df.columns:
        st.subheader("Posisi BBox (cx vs cy)")
        st.scatter_chart(df[["cx", "cy"]].sample(min(2000, len(df))))
    else:
        st.info("Data spasial (cx, cy) tidak tersedia untuk format COCO.")

with tab3:
    st.subheader("Preview Data")
    st.dataframe(df.head(200), use_container_width=True)
    st.caption(f"Menampilkan 200 dari {len(df):,} baris.")
