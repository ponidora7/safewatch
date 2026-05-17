# 🛡️ SafeWatch: Academic ETL Pipeline

> **Proyek Akademik Dicoding** — Data Wrangling, EDA & Dashboard untuk Sistem Monitoring Lansia Berbasis Computer Vision

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Advanced_Submission-orange)

## 🎯 Tujuan Proyek

SafeWatch adalah sistem monitoring lansia yang mendeteksi 3 event kritis secara real-time:
1. **Fall Detection** — Jatuh dengan variasi arah (backward, forward, side)
2. **Smoke/Fire Detection** — Deteksi dini kebakaran dengan segmentasi presisi
3. **Person Presence** — Fondasi untuk modul inactivity detection

Proyek ini fokus pada **pipeline ETL (Extract-Transform-Load)** yang robust sebelum data masuk ke tahap pemodelan.

## 📊 Dataset

| Dataset | Sumber | Tipe | Kelas | Format |
|---------|--------|------|-------|--------|
| `elderly-fall/3` | [Roboflow](https://universe.roboflow.com/elderly-fall-detectionumah/elderly-fall) | Object Detection | 12 (3 fall + 9 normal) | YOLOv8 TXT |
| `fire-smoke-detection-elt66/6` | [Roboflow](https://universe.roboflow.com/fire-nxmk4/fire-smoke-detection-elt66) | Instance Segmentation | 2 (fire, smoke) | COCO JSON |
| `person-detection-bzzy7/1` | [Roboflow](https://universe.roboflow.com/smart-search/person-detection-bzzy7) | Object Detection | 1 (Person) | YOLOv8 TXT |

> ⚠️ **Catatan**: Dataset sudah didownload lokal ke folder `data/raw/`. Jangan commit file gambar ke GitHub — gunakan `.gitkeep` atau Git LFS.

## 🚀 Quick Start

### 1. Clone Repository
```bash
git clone https://github.com/yourusername/safewatch-etl-pipeline.git
cd safewatch-etl-pipeline