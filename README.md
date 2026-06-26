<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Flask-2.3.3-000000?style=for-the-badge&logo=flask&logoColor=white" alt="Flask">
  <img src="https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF?style=for-the-badge&logo=yolo&logoColor=black" alt="YOLOv8">
  <img src="https://img.shields.io/badge/ONNX-Runtime-005CED?style=for-the-badge&logo=onnx&logoColor=white" alt="ONNX">
  <img src="https://img.shields.io/badge/OpenCV-4.8.1-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License">
</p>

<h1 align="center">
  🚢 AVC-Ensemble-Roro-Bengkalis
</h1>

<h3 align="center">
  <em>Automatic Vehicle Counting & Classification System</em><br>
  <em>using Ensemble Deep Learning (YOLOv8 + SSD MobileNet)</em>
</h3>

<p align="center">
  Sistem monitoring dan penghitungan kendaraan otomatis berbasis <strong>Ensemble Deep Learning</strong><br>
  untuk <strong>Pelabuhan Air Putih – Sei Selari, Kabupaten Bengkalis, Riau</strong>
</p>

---

## 📋 Daftar Isi

- [🔍 Tentang Proyek](#-tentang-proyek)
- [✨ Fitur Utama](#-fitur-utama)
- [🏗️ Arsitektur Sistem](#️-arsitektur-sistem)
- [📸 Screenshot Aplikasi](#-screenshot-aplikasi)
- [🛠️ Tech Stack](#️-tech-stack)
- [📦 Instalasi](#-instalasi)
- [🚀 Cara Menjalankan](#-cara-menjalankan)
- [📖 Panduan Penggunaan](#-panduan-penggunaan)
- [🔌 API Reference](#-api-reference)
- [🧠 Model AI](#-model-ai)
- [📊 Dataset](#-dataset)
- [⚙️ Konfigurasi](#️-konfigurasi)
- [📈 Evaluasi & Testing](#-evaluasi--testing)
- [📁 Struktur Proyek](#-struktur-proyek)
- [🤝 Kontribusi](#-kontribusi)
- [📄 Lisensi](#-lisensi)

---

## 🔍 Tentang Proyek

**AVC-Ensemble-Roro-Bengkalis** adalah sistem kecerdasan buatan (AI) yang dirancang untuk mendeteksi, mengklasifikasi, melacak, dan menghitung kendaraan secara **real-time** dari feed video CCTV di area **Pelabuhan Roro Bengkalis**. 

Sistem ini menggunakan pendekatan **Ensemble Deep Learning** yang menggabungkan dua model deteksi objek — **YOLOv8** dan **SSD MobileNet** — melalui mekanisme **Confidence-Aware Fusion** untuk meningkatkan akurasi deteksi, terutama dalam kondisi pencahayaan rendah (malam hari).

### 🎯 Tujuan
- Mengotomasi proses penghitungan kendaraan di pelabuhan
- Mengklasifikasikan kendaraan berdasarkan golongan tarif Indonesia
- Menyediakan dashboard monitoring real-time
- Menghasilkan laporan historis untuk analisis lalu lintas

### 🚗 Klasifikasi Kendaraan

| Golongan | Jenis Kendaraan | Contoh |
|:--------:|:---------------|:-------|
| **Golongan II** | Sepeda Motor | Motor, Skuter |
| **Golongan IVA** | Mobil Penumpang | Sedan, Hatchback, SUV |
| **Golongan IVB** | Kendaraan Niaga Ringan | Pickup, Van, Minibus |
| **Golongan VB** | Kendaraan Niaga Berat | Truk, Bus |

---

## ✨ Fitur Utama

| Fitur | Deskripsi |
|:------|:----------|
| 🎥 **Real-Time Detection** | Deteksi kendaraan secara real-time dari video stream CCTV |
| 🤖 **Ensemble AI** | Kombinasi YOLOv8 + SSD MobileNet dengan Confidence-Aware Fusion |
| 📊 **Dual Monitoring** | Dashboard terpisah untuk monitoring mobil dan motor |
| 🌙 **Night Vision** | Enhancement otomatis menggunakan CLAHE + DCP Dehazing + Gamma Correction |
| 📈 **Laporan Historis** | Laporan harian dengan filter tanggal, chart, dan tabel data |
| 🧪 **Evaluasi Model** | Dashboard evaluasi dengan metrik (Accuracy, Precision, Recall, F1, FPS) |
| 🔄 **Recovery Rate** | Analisis objek yang terlewat YOLO namun berhasil dideteksi SSD |
| 🗃️ **Database Logging** | Pencatatan otomatis setiap kendaraan yang melintas ke SQLite |
| 📉 **Confusion Matrix** | Visualisasi performa per model dengan confusion matrix |
| 🖥️ **System Metrics** | Monitoring penggunaan CPU, Memory, dan Disk |

---

## 🏗️ Arsitektur Sistem

<p align="center">
  <img src="docs/screenshots/05_architecture.png" alt="System Architecture" width="800">
</p>

### Pipeline Deteksi

```
┌──────────────┐     ┌─────────────────────┐     ┌──────────────────┐
│  CCTV Video  │────▶│  Image Enhancement  │────▶│  Model Inference │
│    Feed      │     │  • CLAHE            │     │                  │
│  (1280×720)  │     │  • Gamma Correction │     │  ┌────────────┐  │
│              │     │  • DCP Dehazing     │     │  │  YOLOv8    │  │
└──────────────┘     └─────────────────────┘     │  │  (Primary) │  │
                                                  │  └─────┬──────┘  │
                                                  │        │         │
                                                  │  ┌─────▼──────┐  │
                                                  │  │  SSD       │  │
                                                  │  │  MobileNet │  │
                                                  │  │ (Secondary)│  │
                                                  │  └────────────┘  │
                                                  └────────┬─────────┘
                                                           │
                     ┌─────────────────────┐               │
                     │  Confidence-Aware   │◀──────────────┘
                     │  Ensemble Fusion    │
                     │  • IoU Matching     │
                     │  • Weighted Average │
                     │  • 60% YOLO + 40%   │
                     │    SSD Weights      │
                     └────────┬────────────┘
                              │
                     ┌────────▼────────────┐
                     │  Post-Processing    │
                     │  • NMS              │
                     │  • IoU Tracker      │
                     │  • Line Crossing    │
                     │    Counter          │
                     └────────┬────────────┘
                              │
               ┌──────────────┼──────────────┐
               │              │              │
        ┌──────▼──────┐ ┌────▼─────┐ ┌──────▼──────┐
        │   SQLite    │ │  MJPEG   │ │  Dashboard  │
        │  Database   │ │  Stream  │ │    Web UI   │
        └─────────────┘ └──────────┘ └─────────────┘
```

### Mekanisme Ensemble Fusion

1. **Matching** — Mencocokkan prediksi YOLO & SSD berdasarkan IoU > 0.5 dan kelas yang sama
2. **Matched Boxes** — Rata-rata tertimbang (60% YOLO, 40% SSD) dengan confidence boost +0.05
3. **Unmatched YOLO** — Dipertahankan apa adanya (model utama)
4. **Unmatched SSD** — Hanya dipertahankan jika confidence > 0.60 (recovery mechanism)
5. **Final NMS** — Non-Maximum Suppression untuk menghilangkan duplikasi

---

## 📸 Screenshot Aplikasi

### 🏠 Dashboard Utama
Halaman utama yang menampilkan navigasi ke seluruh fitur sistem monitoring.

<p align="center">
  <img src="docs/screenshots/01_dashboard.png" alt="Dashboard Utama" width="800">
</p>

---

### 🚗 Monitoring Antrian Mobil
Real-time monitoring kendaraan mobil dengan deteksi AI, penghitungan otomatis, dan statistik live.

<p align="center">
  <img src="docs/screenshots/02_monitoring_mobil.png" alt="Monitoring Antrian Mobil" width="800">
</p>

**Fitur pada halaman ini:**
- ▶️ Tombol **Start/Stop AI** untuk menjalankan deteksi
- 📹 Live video feed dengan bounding box dan label kelas kendaraan
- 📊 Real-time counter per golongan kendaraan (IVA, IVB, VB)
- ⚡ Indikator FPS (Frame Per Second) untuk monitoring performa
- 🌙 Toggle CLAHE (Night Vision Enhancement)

---

### 📊 Laporan Kendaraan
Halaman laporan historis dengan chart interaktif dan filter data.

<p align="center">
  <img src="docs/screenshots/03_laporan.png" alt="Laporan Kendaraan" width="800">
</p>

**Fitur pada halaman ini:**
- 📅 Filter berdasarkan rentang tanggal (Start Date - End Date)
- 🏷️ Filter berdasarkan jenis kendaraan
- 📈 Chart tren harian kendaraan
- 🍩 Chart distribusi jenis kendaraan
- 📋 Tabel data detail dengan pagination

---

### 🧪 Evaluasi Model AI
Dashboard evaluasi performa model AI dengan metrik komprehensif.

<p align="center">
  <img src="docs/screenshots/04_evaluasi.png" alt="Evaluasi Model AI" width="800">
</p>

**Fitur pada halaman ini:**
- 🔄 Tombol **Run Evaluation** untuk memulai evaluasi
- 📊 Perbandingan 3 model: YOLOv8, SSD MobileNet, Ensemble
- 📈 Metrik: Accuracy, Precision, Recall, F1-Score, FPS
- 🔢 Confusion Matrix per model (5×5)
- 🔄 Panel **Recovery Rate** — persentase objek terlewat YOLO yang diselamatkan SSD
- 📉 Chart perbandingan performa antar model

---

## 🛠️ Tech Stack

### Backend
| Teknologi | Versi | Fungsi |
|:----------|:------|:-------|
| ![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white) | 3.10+ | Bahasa pemrograman utama |
| ![Flask](https://img.shields.io/badge/Flask-2.3.3-000000?style=flat-square&logo=flask&logoColor=white) | 2.3.3 | Web framework |
| ![OpenCV](https://img.shields.io/badge/OpenCV-4.8.1-5C3EE8?style=flat-square&logo=opencv&logoColor=white) | 4.8.1 | Pemrosesan gambar/video, NMS |
| ![Ultralytics](https://img.shields.io/badge/Ultralytics-8.0+-00FFFF?style=flat-square) | 8.0+ | YOLOv8 inference |
| ![ONNX](https://img.shields.io/badge/ONNX_Runtime-1.16+-005CED?style=flat-square&logo=onnx&logoColor=white) | 1.16+ | SSD MobileNet ONNX inference |
| ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3.2+-F7931E?style=flat-square&logo=scikit-learn&logoColor=white) | 1.3.2+ | Machine learning utilities |
| ![SQLite](https://img.shields.io/badge/SQLite-3-003B57?style=flat-square&logo=sqlite&logoColor=white) | 3 | Database logging |

### Frontend
| Teknologi | Fungsi |
|:----------|:-------|
| ![TailwindCSS](https://img.shields.io/badge/Tailwind_CSS-CDN-06B6D4?style=flat-square&logo=tailwindcss&logoColor=white) | Utility-first CSS framework |
| ![Chart.js](https://img.shields.io/badge/Chart.js-Latest-FF6384?style=flat-square&logo=chart.js&logoColor=white) | Visualisasi chart interaktif |
| ![Google Fonts](https://img.shields.io/badge/Google_Fonts-Inter-4285F4?style=flat-square&logo=google-fonts&logoColor=white) | Tipografi modern |
| Material Icons Round | Ikon Material Design |

---

## 📦 Instalasi

### Prasyarat

- **Python** 3.10 atau lebih baru
- **pip** (Python package manager)
- **Git** (untuk clone repository)
- **GPU** (opsional, untuk percepatan inference)

### Langkah Instalasi

#### 1. Clone Repository

```bash
git clone https://github.com/your-username/AVC-Ensemble-Roro-Bengkalis.git
cd AVC-Ensemble-Roro-Bengkalis
```

#### 2. Buat Virtual Environment

```bash
# Buat virtual environment
python -m venv venv

# Aktivasi virtual environment
# Windows:
venv\Scripts\activate

# Linux/macOS:
source venv/bin/activate
```

#### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

<details>
<summary>📋 <strong>Daftar Lengkap Dependencies</strong> (klik untuk melihat)</summary>

```txt
Flask==2.3.3
Flask-CORS==4.0.0
opencv-python==4.8.1.78
numpy>=1.26.0
ultralytics>=8.0.0
onnxruntime>=1.16.0
scikit-learn>=1.3.2
scipy>=1.11.3
```
</details>

#### 4. Pastikan File Model Tersedia

Pastikan weight model berada di lokasi yang benar:

```
WeightModel/
└── WeightBaru/
    ├── best.onnx      ← YOLOv8 ONNX model (wajib)
    ├── best.pt         ← YOLOv8 PyTorch model (backup)
    └── model.onnx      ← SSD MobileNet ONNX model (wajib)
```

#### 5. Siapkan Video Testing

Letakkan video testing pada folder berikut:

```
VideoTesting/
├── Testing1.mp4    ← Video CCTV untuk monitoring mobil
└── Testing2.mp4    ← Video CCTV untuk monitoring motor
```

---

## 🚀 Cara Menjalankan

### Menjalankan Aplikasi

```bash
# Pastikan virtual environment aktif
python app.py
```

Aplikasi akan berjalan di:

```
🌐 http://localhost:5000/
```

> **💡 Tips:** Aplikasi berjalan pada `0.0.0.0:5000` sehingga dapat diakses dari perangkat lain dalam jaringan yang sama menggunakan IP address komputer Anda.

### Menjalankan Evaluasi Video (Standalone)

```bash
python video_evaluation.py
```

Hasil evaluasi akan disimpan di folder `eval_results/`.

---

## 📖 Panduan Penggunaan

### 1️⃣ Dashboard Utama

Setelah menjalankan aplikasi, buka browser dan akses `http://localhost:5000/`. Anda akan melihat **Dashboard Utama** dengan 3 menu:

| Menu | Deskripsi | Akses |
|:-----|:----------|:------|
| 🚗 **Antrian Mobil** | Monitoring real-time kendaraan roda 4+ | `/antrian-mobil` |
| 🏍️ **Antrian Motor** | Monitoring real-time sepeda motor | `/antrian-motor` |
| 📊 **Evaluasi Model** | Evaluasi performa model AI | `/evaluasi` |
| 📋 **Laporan** | Laporan historis kendaraan | `/laporan` |

### 2️⃣ Monitoring Kendaraan (Mobil/Motor)

1. Klik menu **Antrian Mobil** atau **Antrian Motor**
2. Tekan tombol **▶️ Start AI** untuk memulai deteksi
3. Sistem akan menampilkan:
   - Video feed dengan **bounding box** di setiap kendaraan terdeteksi
   - **Label** kelas kendaraan (Golongan II/IVA/IVB/VB)
   - **Track ID** untuk pelacakan antar-frame
   - **Garis penghitungan** (counting line) — kendaraan dihitung saat melintasi garis
4. Panel statistik menampilkan jumlah kendaraan per golongan secara **live**
5. Klik **⏹️ Stop AI** untuk menghentikan deteksi
6. Toggle **CLAHE** untuk mengaktifkan/menonaktifkan night vision enhancement

### 3️⃣ Melihat Laporan

1. Buka menu **📋 Laporan**
2. Set **rentang tanggal** yang ingin dilihat
3. Pilih **jenis kendaraan** (opsional — bisa filter per golongan)
4. Klik **Generate Laporan**
5. Sistem menampilkan:
   - 📈 **Chart tren harian** — jumlah kendaraan per hari
   - 🍩 **Chart distribusi** — proporsi jenis kendaraan
   - 📊 **Chart distribusi per jam** — pola lalu lintas dalam sehari
   - 📋 **Tabel data** — detail setiap kendaraan yang tercatat

### 4️⃣ Evaluasi Model AI

1. Buka menu **🧪 Evaluasi Model**
2. Klik tombol **🔄 Run Evaluation**
3. Sistem akan mengevaluasi 3 model pada dataset validasi (125 gambar):
   - **YOLOv8** (model primer)
   - **SSD MobileNet** (model sekunder)
   - **Ensemble** (gabungan keduanya)
4. Hasil yang ditampilkan:
   - **Accuracy, Precision, Recall, F1-Score** per model
   - **FPS** (kecepatan inference)
   - **Confusion Matrix** (5×5 termasuk background)
   - **Recovery Rate** — persentase objek terlewat YOLO yang diselamatkan SSD
   - **Chart perbandingan** ketiga model

---

## 🔌 API Reference

### 📄 Halaman (Page Routes)

| Method | Endpoint | Deskripsi |
|:------:|:---------|:----------|
| `GET` | `/` atau `/dashboard` | Dashboard utama |
| `GET` | `/antrian-mobil` | Halaman monitoring mobil |
| `GET` | `/antrian-motor` | Halaman monitoring motor |
| `GET` | `/laporan` | Halaman laporan kendaraan |
| `GET` | `/evaluasi` | Halaman evaluasi model AI |

### 📹 Video Streaming

| Method | Endpoint | Deskripsi |
|:------:|:---------|:----------|
| `GET` | `/video_feed` | MJPEG stream monitoring mobil |
| `GET` | `/video_feed_motor` | MJPEG stream monitoring motor |

### 🚗 API Mobil

| Method | Endpoint | Deskripsi |
|:------:|:---------|:----------|
| `GET` | `/api/status` | Status deteksi mobil (running, counts, FPS) |
| `POST` | `/api/start` | Mulai deteksi mobil |
| `POST` | `/api/stop` | Hentikan deteksi mobil |

### 🏍️ API Motor

| Method | Endpoint | Deskripsi |
|:------:|:---------|:----------|
| `GET` | `/api/motor/status` | Status deteksi motor |
| `POST` | `/api/motor/start` | Mulai deteksi motor |
| `POST` | `/api/motor/stop` | Hentikan deteksi motor |

### 📊 API Data & Sistem

| Method | Endpoint | Params | Deskripsi |
|:------:|:---------|:-------|:----------|
| `GET` | `/api/system_metrics` | — | Metrik sistem (CPU, memory, disk) |
| `POST` | `/api/clahe/toggle` | — | Toggle CLAHE enhancement (auto/on/off) |
| `GET` | `/api/laporan_data` | — | Data historis kendaraan (grouped) |
| `GET` | `/api/vehicle-reports` | `start_date`, `end_date`, `vehicle_type` | Data kendaraan dengan filter |
| `POST` | `/api/run_evaluation` | — | Jalankan evaluasi model (3 model + Recovery Rate) |

### 📝 Contoh Response API

<details>
<summary><code>GET /api/status</code></summary>

```json
{
  "running": true,
  "fps": 24.5,
  "counts": {
    "Golongan IVA": 12,
    "Golongan IVB": 5,
    "Golongan VB": 3
  },
  "total": 20,
  "clahe_mode": "auto"
}
```
</details>

<details>
<summary><code>GET /api/vehicle-reports?start_date=2026-01-01&end_date=2026-01-31</code></summary>

```json
{
  "data": [
    {
      "id": 1,
      "waktu_melintas": "2026-01-15 08:30:45",
      "jenis_kendaraan": "Golongan IVA",
      "track_id": 42,
      "video_source": "Ensemble"
    }
  ],
  "total": 150
}
```
</details>

---

## 🧠 Model AI

### YOLOv8 (Primary Model)

| Parameter | Nilai |
|:----------|:------|
| **Arsitektur** | YOLOv8 Nano (custom trained) |
| **Format** | ONNX (opset 17) / PyTorch (.pt) |
| **Input Size** | 640 × 640 |
| **Confidence Threshold** | 0.45 |
| **Jumlah Kelas** | 4 |
| **Weight File** | `WeightModel/WeightBaru/best.onnx` |

### SSD MobileNet (Secondary Model)

| Parameter | Nilai |
|:----------|:------|
| **Arsitektur** | SSD MobileNet (custom trained) |
| **Format** | ONNX |
| **Input Size** | 640 × 640 |
| **Confidence Threshold** | 0.40 |
| **Skip Interval** | Setiap 3 frame (optimasi performa) |
| **Weight File** | `WeightModel/WeightBaru/model.onnx` |

### Ensemble (Confidence-Aware Fusion)

| Parameter | Nilai |
|:----------|:------|
| **IoU Threshold (Matching)** | 0.50 |
| **YOLO Weight** | 60% |
| **SSD Weight** | 40% |
| **Confidence Boost** | +0.05 (maks 0.99) |
| **SSD Unmatched Min Confidence** | 0.60 |

---

## 📊 Dataset

| Item | Detail |
|:-----|:-------|
| **Sumber** | [Roboflow](https://roboflow.com/) (workspace: `hansora`) |
| **Total Gambar** | 1.562 gambar |
| **Format** | YOLOv8 (YOLO annotation) |
| **Resolusi** | 640 × 640 (resized/stretched) |
| **Split** | Train / Valid / Test |
| **Jumlah Kelas** | 4 (Gol. II, IVA, IVB, VB) |

### Augmentasi yang Diterapkan (3× per gambar sumber)

- 🔆 Brightness: ±19%
- 🔵 Gaussian Blur: 0 – 1.1px
- 🧂 Salt & Pepper Noise: 1.56%

### Struktur Dataset

```
Dataset/
├── data.yaml              # Konfigurasi YOLOv8 (nc: 4, class names)
├── README.dataset.txt
├── README.roboflow.txt
├── train/
│   ├── images/            # Gambar training (~1300+)
│   └── labels/            # Label YOLO format
├── valid/
│   ├── images/            # Gambar validasi (125)
│   └── labels/
└── test/
    ├── images/            # Gambar testing (60)
    └── labels/
```

---

## ⚙️ Konfigurasi

### Parameter Deteksi (`ai_engine.py`)

```python
# Confidence Thresholds
YOLO_CONF = 0.45          # Minimum confidence YOLOv8
SSD_CONF = 0.40           # Minimum confidence SSD

# Ensemble Parameters
SSD_SKIP_INTERVAL = 3     # Jalankan SSD setiap N frame
ENSEMBLE_IOU_THRESH = 0.5 # IoU threshold untuk matching

# Tracker Parameters
SimpleTracker(
    max_lost=15,           # Maksimum frame tanpa deteksi sebelum track dihapus
    iou_threshold=0.3      # IoU threshold untuk matching antar-frame
)
```

### Sumber Video (`app.py`)

```python
VIDEO_SOURCE_MOBIL = 'VideoTesting/Testing1.mp4'    # Video monitoring mobil
VIDEO_SOURCE_MOTOR = 'VideoTesting/Testing2.mp4'    # Video monitoring motor
```

### Kelas Kendaraan

```python
VEHICLE_CLASSES = [
    'Golongan II',     # Sepeda Motor
    'Golongan IVA',    # Mobil Penumpang
    'Golongan IVB',    # Pickup/Van
    'Golongan VB'      # Truk/Bus
]
```

### CLAHE Night Vision

Mode CLAHE dapat diubah melalui API:
- **`auto`** — Aktif otomatis jika brightness < 80 (default)
- **`on`** — Selalu aktif
- **`off`** — Selalu nonaktif

```bash
# Toggle via API
curl -X POST http://localhost:5000/api/clahe/toggle
```

---

## 📈 Evaluasi & Testing

### Evaluasi Berbasis Gambar

Diakses melalui halaman **Evaluasi Model** (`/evaluasi`) atau API:

```bash
curl -X POST http://localhost:5000/api/run_evaluation
```

**Metrik yang dihitung:**
- ✅ **Accuracy** — Persentase prediksi benar
- 🎯 **Precision** — Ketepatan prediksi positif
- 📡 **Recall** — Kemampuan mendeteksi semua objek
- ⚖️ **F1-Score** — Harmonic mean dari Precision & Recall
- ⚡ **FPS** — Kecepatan inference
- 📊 **mAP@50** — Mean Average Precision pada IoU 0.50
- 🔢 **Confusion Matrix** — Matriks 5×5 (4 kelas + background)
- 🔄 **Recovery Rate** — Objek terlewat YOLO yang diselamatkan SSD

### Evaluasi Berbasis Video (Standalone)

```bash
python video_evaluation.py
```

**Output:**
- `eval_results/report_video.csv` — Akurasi per video
- `eval_results/report_vehicle.csv` — Breakdown per jenis kendaraan
- Screenshot kendaraan saat melintas garis penghitungan

### Video Testing Tersedia

| Video | Kondisi | Kendaraan |
|:------|:--------|:----------|
| Testing System Pagi ke Sore Mobil | Pagi → Sore | Mobil |
| Testing System Malam Mobil | Malam Hari | Mobil |
| Testing System Pagi Motor | Pagi Hari | Motor |
| Testing System Malam Motor | Malam Hari | Motor |
| Testing System Siang ke Sore Motor | Siang → Sore | Motor |

---

## 📁 Struktur Proyek

```
AVC-Ensemble-Roro-Bengkalis/
│
├── 📄 app.py                    # Aplikasi Flask utama (routes, API, streaming)
├── 🧠 ai_engine.py              # Engine deteksi AI (YOLOv8, SSD, Ensemble, Tracker)
├── 📊 ai_evaluator.py           # Evaluator model (metrik, confusion matrix)
├── 🎬 video_evaluation.py       # Evaluasi berbasis video (standalone)
├── 📋 requirements.txt          # Daftar dependencies Python
├── 🗃️ laporan_kendaraan.db      # Database SQLite
├── 📝 README.md                 # Dokumentasi ini
│
├── 📁 templates/                # Template HTML (Jinja2)
│   ├── base.html                # Layout dasar (navbar, footer)
│   ├── dashboard_home.html      # Dashboard utama
│   ├── antrian_mobil.html       # Monitoring mobil
│   ├── antrian_motor.html       # Monitoring motor
│   ├── laporan.html             # Halaman laporan
│   └── evaluasi.html            # Evaluasi model AI
│
├── 📁 static/                   # Aset statis
│   ├── css/style.css            # Custom CSS
│   ├── js/main.js               # JavaScript utama
│   └── debug_results/           # Hasil debug evaluasi
│
├── 📁 WeightModel/              # Model weights
│   └── WeightBaru/
│       ├── best.onnx            # YOLOv8 ONNX
│       ├── best.pt              # YOLOv8 PyTorch
│       └── model.onnx           # SSD MobileNet ONNX
│
├── 📁 Dataset/                  # Dataset training/validasi/testing
│   ├── data.yaml                # Konfigurasi dataset
│   ├── train/                   # Data training
│   ├── valid/                   # Data validasi
│   └── test/                    # Data testing
│
├── 📁 VideoTesting/             # Video untuk testing live
├── 📁 TestingSystem/            # Video evaluasi sistem
├── 📁 eval_results/             # Hasil evaluasi video
│
└── 📁 docs/                     # Dokumentasi
    └── screenshots/             # Screenshot aplikasi
```

---

## 🗄️ Database Schema

**File:** `laporan_kendaraan.db` (SQLite)

### Tabel: `detail_kendaraan`

| Kolom | Tipe | Deskripsi |
|:------|:-----|:----------|
| `id` | `INTEGER` PRIMARY KEY AUTOINCREMENT | ID unik |
| `waktu_melintas` | `TEXT` | Timestamp (YYYY-MM-DD HH:MM:SS) |
| `jenis_kendaraan` | `TEXT` | Golongan kendaraan (II/IVA/IVB/VB) |
| `track_id` | `INTEGER` | ID tracking objek |
| `video_source` | `TEXT` | Sumber deteksi (default: "Ensemble") |

---

## 🤝 Kontribusi

Kontribusi sangat diterima! Ikuti langkah berikut:

1. **Fork** repository ini
2. **Buat branch** fitur baru:
   ```bash
   git checkout -b feature/fitur-baru
   ```
3. **Commit** perubahan:
   ```bash
   git commit -m "feat: tambah fitur baru"
   ```
4. **Push** ke branch:
   ```bash
   git push origin feature/fitur-baru
   ```
5. Buat **Pull Request**

### Konvensi Commit

| Prefix | Deskripsi |
|:-------|:----------|
| `feat:` | Fitur baru |
| `fix:` | Bug fix |
| `docs:` | Perubahan dokumentasi |
| `refactor:` | Refactoring kode |
| `test:` | Menambah/memperbaiki test |
| `chore:` | Maintenance |

---

## 📄 Lisensi

Proyek ini dilisensikan di bawah **MIT License**. Lihat file [LICENSE](LICENSE) untuk detail lebih lanjut.

---

<p align="center">
  <strong>Dikembangkan untuk</strong><br>
  <em>Dinas Perhubungan Kabupaten Bengkalis</em><br>
  <em>Pelabuhan Air Putih – Sei Selari</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Made%20with-❤️-red?style=for-the-badge" alt="Made with Love">
  <img src="https://img.shields.io/badge/Powered%20by-AI-5D3EBC?style=for-the-badge" alt="Powered by AI">
</p>