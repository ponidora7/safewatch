# 📋 SafeWatch Data Dictionary

Dokumen ini mendefinisikan setiap field dalam dataset hasil processing pipeline ETL SafeWatch.

## 🔹 Metadata Umum

| Field | Tipe | Range/Contoh | Deskripsi | Sumber |
|-------|------|--------------|-----------|--------|
| `dataset` | string | `"fall_detection"`, `"smoke_fire"`, `"person_detection"` | Nama sumber dataset asal | Derived dari folder name |
| `split` | string | `"train"`, `"valid"`, `"test"` | Subset pembagian data untuk training/validation/testing | Derived dari struktur folder |
| `image_path` | string | `".../fall_detection/train/images/img001.jpg"` | Path absolut ke file gambar | Original download |
| `label_path` | string | `".../fall_detection/train/labels/img001.txt"` | Path absolut ke file anotasi | Original download |
| `img_exists` | boolean | `True`/`False` | Flag: apakah file gambar dapat dibaca oleh OpenCV | Computed (assessing) |
| `img_width` | integer | `640`, `1920`, dll | Lebar gambar dalam pixel | Computed (OpenCV) |
| `img_height` | integer | `480`, `1080`, dll | Tinggi gambar dalam pixel | Computed (OpenCV) |

## 🔹 Annotation Fields (YOLO & COCO Unified)

| Field | Tipe | Range | Deskripsi | Sumber |
|-------|------|-------|-----------|--------|
| `class_id` | integer | `0`-`11` | ID numerik kelas sesuai definisi di `data.yaml` atau COCO categories | Original annotation |
| `class_name` | string | `"Fall-Forward"`, `"smoke"`, `"Person"`, `"background"` | Nama human-readable kelas | Mapping dari config |
| `bbox_x_center` | float | `0.0` - `1.0` | Koordinat pusat bounding box pada sumbu X (normalized) | Original annotation |
| `bbox_y_center` | float | `0.0` - `1.0` | Koordinat pusat bounding box pada sumbu Y (normalized) | Original annotation |
| `bbox_width` | float | `0.0` - `1.0` | Lebar bounding box (normalized terhadap lebar gambar) | Original annotation |
| `bbox_height` | float | `0.0` - `1.0` | Tinggi bounding box (normalized terhadap tinggi gambar) | Original annotation |
| `annotation_count` | integer | `0`, `1`, `2`, ... | Jumlah total objek dalam gambar tersebut | Computed saat parsing |
| `segmentation` | list/None | `[[x1,y1,x2,y2,...]]` atau `None` | Polygon vertices untuk instance segmentation (hanya COCO) | Original COCO annotation |

## 🔹 Computed Fields (Post-Processing)

| Field | Tipe | Range | Deskripsi | Computed By |
|-------|------|-------|-----------|-------------|
| `bbox_x_px` | float | `0` - `img_width` | Pusat bbox X dalam pixel | `bbox_x_center × img_width` |
| `bbox_y_px` | float | `0` - `img_height` | Pusat bbox Y dalam pixel | `bbox_y_center × img_height` |
| `bbox_w_px` | float | `0` - `img_width` | Lebar bbox dalam pixel | `bbox_width × img_width` |
| `bbox_h_px` | float | `0` - `img_height` | Tinggi bbox dalam pixel | `bbox_height × img_height` |
| `bbox_area_px` | float | `0` - `img_width×img_height` | Luas bbox dalam pixel² | `bbox_w_px × bbox_h_px` |
| `bbox_area_norm` | float | `0.0` - `1.0` | Luas bbox relatif terhadap gambar | `bbox_width × bbox_height` |
| `aspect_ratio` | float | `0.01` - `100.0` | Rasio lebar terhadap tinggi bbox | `bbox_w_px / bbox_h_px` |

## 🔹 Quality Flag Fields

Field-field ini digunakan untuk filtering dan analisis kualitas data.

| Field | Tipe | Meaning | Threshold/Criteria |
|-------|------|---------|-------------------|
| `is_background` | boolean | Gambar tidak memiliki objek terdeteksi | `class_name == "background"` |
| `is_tiny` | boolean | Bbox terlalu kecil, berpotensi noise | `bbox_w_px < 10` OR `bbox_h_px < 10` |
| `is_giant` | boolean | Bbox terlalu besar, berpotensi anomali | `bbox_width > 0.9` OR `bbox_height > 0.9` |
| `is_extreme_aspect` | boolean | Aspect ratio ekstrem (sangat memanjang) | `aspect_ratio < 0.1` OR `> 10` |
| `is_minority` | boolean | Kelas dengan frekuensi rendah | Count < `median_count × 0.3` |

## 🔹 Penggunaan dalam Modeling

> ⚠️ **Penting**: Field-field berikut **TIDAK BOLEH** digunakan sebagai fitur input untuk model:
> - `class_name`, `class_id` (target variable)
> - `is_background` (indikator label, bukan fitur)
> - Flag kualitas (`is_tiny`, dll) hanya untuk filtering preprocessing

### ✅ Fitur yang Boleh Digunakan untuk Feature Engineering:
- `bbox_area_norm`, `aspect_ratio` (geometric features)
- `bbox_x_center`, `bbox_y_center` (spatial features)
- `img_width`, `img_height` (context features)

### 🎯 Target Variable:
- Untuk classification: `class_name` (dengan mapping ke binary: `is_fall`)
- Untuk detection: kombinasi `bbox_*` + `class_id`

## 🔹 Contoh Query

```python
import pandas as pd

df = pd.read_csv("data/processed/cleaned_master.csv")

# Filter hanya data model-ready
model_ready = df[
    (df['img_exists'] == True) & 
    (df['is_background'] == False) & 
    (df['is_tiny'] == False) &
    (df['is_giant'] == False)
]

# Analisis distribusi kelas untuk fall detection
fall_data = model_ready[model_ready['dataset'] == 'fall_detection']
print(fall_data['class_name'].value_counts())

# Ekstrak geometric features untuk modeling
features = model_ready[['bbox_area_norm', 'aspect_ratio', 'bbox_x_center', 'bbox_y_center']].copy()