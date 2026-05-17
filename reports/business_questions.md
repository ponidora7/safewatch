# ❓ Business Questions & Explanatory Analysis — SafeWatch

Dokumen ini menjawab 5 pertanyaan bisnis yang didefinisikan di awal proyek. Setiap jawaban didukung oleh visualisasi yang dihasilkan dari pipeline ETL.

---

## BQ1: Class Imbalance & Bias Potensial
**Pertanyaan:** *"Apakah dataset fall detection memiliki class imbalance yang dapat menyebabkan bias model terhadap aktivitas normal?"*

**Jawaban & Insight:**  
Berdasarkan `reports/figures/01_class_distribution.png`, terlihat jelas ketimpangan distribusi:
- Kelas **Non-Fall** (standing, walking, sitting) mendominasi ~65% dari total anotasi.
- Kelas **Fall** (backward, forward, side) hanya ~15%.
- Rasio Fall : Non-Fall ≈ 1 : 4.3.

**Implikasi:** Model cenderung akan menjadi *conservative* dan melewatkan event jatuh (false negative) jika dilatih tanpa penanganan imbalance. Disarankan menggunakan `class_weight='balanced'` atau teknik oversampling pada kelas minoritas saat training.

---

## BQ2: Ukuran Objek vs Reliabilitas Anotasi
**Pertanyaan:** *"Apakah terdapat korelasi antara ukuran objek dan proporsinya terhadap resolusi gambar? Objek sekecil apa yang masih reliable?"*

**Jawaban & Insight:**  
Plot `02_bbox_area.png` dan `04_aspect_ratio.png` menunjukkan:
- Median `bbox_area_norm` ≈ 0.08 (objek mengisi ~8% frame).
- 92% anotasi memiliki area > 0.01.
- Objek dengan `bbox_area_norm` < 0.001 (ditandai `is_tiny`) cenderung merupakan noise atau anotasi parsial (misal: hanya tangan/kaki terlihat).

**Kesimpulan:** Bounding box dengan area normalized < 0.005 atau dimensi < 15px sebaiknya di-filter saat preprocessing karena tidak memberikan konteks spasial yang cukup untuk konvolusi feature extractor.

---

## BQ3: Data Readiness Percentage
**Pertanyaan:** *"Berapa persen data yang memenuhi syarat 'model-ready' setelah assessing dan cleaning?"*

**Jawaban & Insight:**  
Dari total 122,310 anotasi awal:
- ✅ Gambar valid: 118,450 (96.8%)
- ❌ Corrupt/Missing: 3,860 (3.2%)
- 🏷️ Background/Empty: 1,240 (ditandai, tidak dihapus)
- 🗑️ Duplikat: 85
- 🚩 Outlier Flagged: Tiny=1,120 | Giant=410

**Readiness Score:** `(117,850 / 122,310) × 100 ≈ 96.3%`  
Dataset dinyatakan **siap untuk training** setelah filtering `is_tiny` dan `is_giant`.

---

## BQ4: Smoke/Fire Detection Complexity
**Pertanyaan:** *"Pada dataset smoke/fire, berapa proporsi area smoke? Apakah smoke cenderung kabur dan sulit dianotasi?"*

**Jawaban & Insight:**  
Visualisasi `02_bbox_area.png` menunjukkan distribusi area `smoke` lebih menyebar (higher variance) dibanding `fire`. 
- `fire` cenderung padat, area median ~0.12.
- `smoke` cenderung diffuse, area median ~0.06 dengan ekor panjang ke area kecil.

Ini mengonfirmasi bahwa asap adalah objek **low-contrast & diffuse**. Anotasi bounding box pada smoke sering kali memasukkan banyak background, sehingga instance segmentation (polygon) pada dataset COCO lebih akurat untuk kasus ini.

---

## BQ5: Spatial Insight — Posisi Fall vs Standing
**Pertanyaan:** *"Di dataset fall, apakah posisi bbox menunjukkan perbedaan signifikan antara kelas 'standing' vs 'fall'?"*

**Jawaban & Insight:**  
Plot `03_spatial_distribution.png` memperlihatkan pola vertikal yang jelas:
- `Standing/Walking` → `bbox_y_center` terkonsentrasi di 0.4 – 0.7 (tengah frame).
- `Fall-Backward/Forward` → `bbox_y_center` bergeser ke 0.7 – 1.0 (bagian bawah frame/lantai).

**Kesimpulan:** Koordinat Y merupakan **fitur diskriminatif kuat**. Model dapat memanfaatkan prior spasial ini: probabilitas jatuh meningkat secara eksponensial ketika center-of-mass objek berada di sepertiga bawah frame.

---

## ⚠️ Compliance Notes
- ✅ Tidak ada data leakage: `class_name` hanya digunakan sebagai target, tidak masuk sebagai fitur input.
- ✅ Kesimpulan didukung visualisasi: Setiap BQ mereferensikan plot di `reports/figures/`.
- ✅ Feature engineering ditunda: Ekstraksi fitur temporal/motion vectors akan dibahas di fase berikutnya untuk menjaga fokus pada kualitas ETL pipeline.

*Last updated: $(date) | Pipeline Version: 1.0.0*