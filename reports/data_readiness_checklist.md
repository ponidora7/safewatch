# Data Readiness Checklist — SafeWatch

Dokumen ini digunakan untuk memvalidasi kesiapan data sebelum masuk ke tahap modelling.

## ✅ Checklist Kualitas Data

### A. Kelengkapan Data
- [ ] Semua file gambar memiliki file label yang sesuai
- [ ] Tidak ada gambar tanpa anotasi (jika tidak disengaja)
- [ ] Jumlah total anotasi sesuai ekspektasi

### B. Validitas Anotasi
- [ ] Semua nilai bbox dalam rentang valid (0–1 untuk YOLO)
- [ ] Tidak ada bbox dengan area = 0 atau negatif
- [ ] Semua `class_id` ada dalam mapping yang terdefinisi
- [ ] Aspect ratio bbox dalam batas wajar (< 10)

### C. Keseimbangan Kelas
- [ ] Setiap kelas memiliki minimal 50 sampel
- [ ] Rasio kelas mayoritas:minoritas < 10:1
- [ ] Distribusi pada split train/val/test proporsional

### D. Kualitas Gambar
- [ ] Semua file gambar dapat dibuka (tidak korup)
- [ ] Resolusi minimal 320×320 piksel
- [ ] Format gambar didukung (JPG/PNG)

### E. Pipeline
- [ ] File `safewatch_clean.csv` berhasil dibuat
- [ ] File `safewatch_clean.parquet` berhasil dibuat
- [ ] `model_ready_manifest.csv` sudah di-generate
- [ ] Semua unit tests lulus (`pytest tests/`)

## 📊 Hasil Validasi Terakhir

| Tanggal | Total Anotasi | Retained | Retention Rate | Status |
|---------|---------------|----------|----------------|--------|
| — | — | — | — | — |

*Diperbarui otomatis oleh `scripts/export_ready.py`*
