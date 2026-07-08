# ♻️ Deteksi Sampah Organik & Anorganik dengan YOLO

Proyek ini merupakan implementasi **Computer Vision** menggunakan model **YOLO (You Only
Look Once)** untuk mendeteksi dan mengklasifikasikan sampah ke dalam dua kategori utama:
**organik** dan **anorganik**. Proyek dibuat sebagai tugas mata kuliah dengan pendekatan
object detection real-time.

## 📌 Latar Belakang Masalah

Pemilahan sampah organik dan anorganik masih banyak dilakukan secara manual, sehingga
rentan terjadi kesalahan pemilahan yang berdampak pada proses daur ulang dan pengelolaan
sampah yang tidak optimal. Dengan menggunakan model deteksi objek berbasis YOLO, proses
identifikasi jenis sampah dapat dilakukan secara otomatis dan real-time melalui kamera,
sehingga dapat menjadi dasar bagi sistem tempat sampah pintar (smart trash bin) atau alat
bantu edukasi pemilahan sampah.

---

## 🚀 Fungsi / Fitur

- **Deteksi objek real-time** untuk mengenali sampah organik dan anorganik menggunakan model YOLO.
- **Klasifikasi 2 kelas**: `organik` dan `anorganik`, dengan bounding box dan skor confidence pada tiap objek.
- **Mendukung 3 jenis input**:
  - Gambar statis (`.jpg`, `.png`)
  - Video (`.mp4`, `.avi`, `.mov`)
  - Webcam / kamera secara langsung
- **Ringkasan hasil deteksi**, menampilkan jumlah objek organik vs anorganik yang terdeteksi pada tiap frame/gambar.
- **Script training** (`src/train.py`) untuk melatih ulang (fine-tuning) model dengan dataset sendiri.
- **Script inference CLI** (`src/detect.py`) untuk menjalankan deteksi dari terminal.
- **Aplikasi demo interaktif** (`app.py`) berbasis Streamlit dengan antarmuka web sederhana — cocok untuk presentasi/mini expo, mendukung upload gambar, upload video, maupun capture langsung dari webcam browser.

---

## 🛠️ Instalasi

### 1. Prasyarat

- Python 3.9 atau lebih baru
- Git
- (Opsional) GPU + CUDA untuk mempercepat training

### 2. Clone Repository

```bash
git clone https://github.com/USERNAME/waste-detection-yolo.git
cd waste-detection-yolo
```

### 3. Buat Virtual Environment (disarankan)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 4. Install Dependency

```bash
pip install -r requirements.txt
```

### 5. Siapkan Dataset

Letakkan dataset (format YOLO) pada folder `data/` sesuai struktur yang dijelaskan pada
[`data/README.md`](data/README.md), lalu sesuaikan file `data/data.yaml`.

---

## ⚙️ Cara Kerja

1. **Persiapan Dataset**
   Dataset gambar sampah dikumpulkan dan diberi anotasi bounding box untuk dua kelas:
   `organik` dan `anorganik`, mengikuti format label YOLO.

2. **Training Model**
   Model YOLOv8 (pretrained pada dataset COCO) dilatih ulang (transfer learning)
   menggunakan dataset sampah tersebut agar mampu mengenali kedua kelas baru.

   ```bash
   python src/train.py --data data/data.yaml --epochs 50 --imgsz 640 --model yolov8n.pt
   ```

   Bobot model terbaik akan tersimpan otomatis di `models/waste-yolo/weights/best.pt`.

   > ⚠️ **Catatan**: Pada beberapa environment (terutama Windows + versi Ultralytics tertentu),
   > hasil training bisa tersimpan di path bersarang seperti
   > `runs/detect/models/waste-yolo/weights/best.pt` alih-alih langsung di `models/waste-yolo/weights/best.pt`.
   > Jika file tidak ditemukan di lokasi yang diharapkan, cari dengan perintah berikut lalu
   > gunakan path yang benar-benar muncul sebagai nilai `--weights`:
   >
   > ```powershell
   > Get-ChildItem -Path . -Recurse -Filter *.pt | Select-Object FullName
   > ```

3. **Proses Deteksi (Inference)**
   Model yang telah dilatih menerima input berupa gambar/video/webcam. Setiap
   frame diproses oleh YOLO untuk menghasilkan:
   - Koordinat bounding box tiap objek sampah yang terdeteksi,
   - Label kelas (`organik`/`anorganik`),
   - Skor confidence (tingkat keyakinan model).

   ```bash
   # Deteksi pada gambar
   python src/detect.py --source contoh.jpg --weights models/waste-yolo/weights/best.pt

   # Deteksi pada video
   python src/detect.py --source video.mp4 --weights models/waste-yolo/weights/best.pt

   # Deteksi real-time via webcam
   python src/detect.py --source 0 --weights models/waste-yolo/weights/best.pt
   ```

4. **Output & Ringkasan**
   Hasil deteksi ditampilkan dengan kotak pembatas (bounding box) berwarna beserta label
   dan confidence pada layar, serta ringkasan jumlah masing-masing kategori sampah yang
   terdeteksi.

5. **Demo Interaktif (Mini Expo)**
   Untuk presentasi langsung, jalankan aplikasi web Streamlit:
   ```bash
   streamlit run app.py
   ```
   Aplikasi ini memungkinkan audiens mengunggah gambar/video atau mengambil foto langsung
   dari webcam untuk melihat hasil deteksi secara interaktif.

### Alur Sistem

```
 Input (Gambar/Video/Webcam)
          │
          ▼
   Preprocessing Frame
          │
          ▼
   Model YOLO (best.pt)
          │
          ▼
  Bounding Box + Label + Confidence
          │
          ▼
  Ringkasan: Jumlah Organik vs Anorganik
          │
          ▼
   Tampilan Output (CLI / Streamlit)
```

---

## 📊 Hasil Evaluasi Model

Model telah dilatih (fine-tuning dari `yolov8n.pt`) menggunakan dataset sampah organik/anorganik
dan dievaluasi pada data validasi. Berikut hasil evaluasi yang diperoleh:

| Metrik    | Nilai         | Keterangan                                                         |
| --------- | ------------- | ------------------------------------------------------------------ |
| Precision | 0.9048 (≈90%) | Dari semua objek yang dideteksi, ~90% benar (bukan false positive) |
| Recall    | 0.8870 (≈89%) | Dari semua objek sebenarnya, ~89% berhasil terdeteksi model        |
| mAP50     | 0.9318 (≈93%) | Akurasi deteksi pada IoU threshold 0.5                             |
| mAP50-95  | 0.6800 (≈68%) | Akurasi rata-rata pada rentang IoU 0.5–0.95 (metrik lebih ketat)   |

Jumlah data yang dievaluasi: 345 instance kelas `organik` dan 312 instance kelas `anorganik`.

Hasil ini menunjukkan model sudah cukup andal untuk mendeteksi dan membedakan sampah organik
dan anorganik, meskipun masih menggunakan varian YOLO paling ringan (`yolov8n`). Akurasi berpotensi
ditingkatkan lebih lanjut dengan menambah jumlah epoch, memperbanyak/memperkaya variasi dataset,
atau menggunakan varian model yang lebih besar (`yolov8s`/`yolov8m`).

---

## 🖼️ Tampilan Hasil

> Tangkapan layar dan contoh video hasil deteksi akan diletakkan pada folder
> [`results/`](results/) — silakan tambahkan gambar/GIF hasil deteksi kamu di sana
> (`results/sample_images/` dan `results/sample_videos/`), lalu tautkan seperti contoh
> di bawah ini:

|                 Gambar Asli                  |                Hasil Deteksi                |
| :------------------------------------------: | :-----------------------------------------: |
| ![sebelum](results/sample_images/before.jpg) | ![sesudah](results/sample_images/after.jpg) |

Contoh ringkasan output pada terminal:

```
Ringkasan deteksi: {'organik': 3, 'anorganik': 2}
```

Contoh tampilan aplikasi demo (Streamlit):

- Upload gambar → tekan tombol **Jalankan Deteksi** → hasil bounding box & ringkasan tampil otomatis.
- Tab **Webcam** memungkinkan pengambilan foto langsung untuk demo real-time saat mini expo.

---

## 📁 Struktur Folder

```
waste-detection-yolo/
├── app.py                  # Aplikasi demo interaktif (Streamlit)
├── requirements.txt        # Daftar dependency Python
├── data/
│   ├── data.yaml           # Konfigurasi dataset untuk YOLO
│   └── README.md           # Panduan struktur dataset
├── src/
│   ├── train.py            # Script training model
│   └── detect.py           # Script inference (gambar/video/webcam)
├── models/                  # Hasil training (bobot model) disimpan di sini
├── results/
│   ├── sample_images/       # Contoh hasil deteksi (gambar)
│   └── sample_videos/       # Contoh hasil deteksi (video)
└── notebooks/               # (Opsional) notebook eksplorasi/training di Colab
```

---

## 🧩 Troubleshooting (Masalah Umum)

**1. `FileNotFoundError: ... best.pt` saat menjalankan `detect.py`**
Artinya file model belum ada di path yang disebutkan. Penyebab umum:

- Training belum pernah dijalankan sampai selesai (masih memakai model pretrained kosong)
- Training sempat dibatalkan (`Ctrl+C`) sebelum epoch pertama selesai

Solusi: jalankan ulang `src/train.py` sampai selesai (jangan dihentikan di tengah), lalu cek lokasi file
weights yang benar-benar terbentuk dengan:

```powershell
Get-ChildItem -Path . -Recurse -Filter *.pt | Select-Object FullName
```

Gunakan path yang muncul dari hasil pencarian tersebut sebagai nilai `--weights`.

**2. Path weights tersimpan di lokasi tidak terduga (misal `runs/detect/models/waste-yolo/weights/best.pt`)**
Ini bisa terjadi tergantung versi Ultralytics/OS. Solusinya cukup gunakan path yang benar-benar ada
(hasil pencarian `Get-ChildItem`/`find`), bukan path default di dokumentasi ini. Atau, salin file
`best.pt` ke lokasi standar `models/waste-yolo/weights/` agar konsisten dengan contoh perintah di README ini:

```powershell
mkdir models\waste-yolo\weights
copy "runs\detect\models\waste-yolo\weights\best.pt" "models\waste-yolo\weights\best.pt"
```

**3. Training terasa sangat lambat / laptop tidak punya GPU**
Kecilkan parameter training agar lebih ringan diproses CPU:

```bash
python src/train.py --data data/data.yaml --epochs 10 --imgsz 320 --batch 4 --model yolov8n.pt
```

**4. Ingin membatalkan training yang sedang berjalan**
Tekan `Ctrl + C` di terminal. Checkpoint terakhir (jika ada) akan tersimpan sebagai `last.pt`,
namun disarankan menjalankan ulang training sampai selesai untuk hasil yang optimal.

---

## 👤 Author

Dikembangkan sebagai proyek tugas mata kuliah Computer Vision.

## 📄 Lisensi

Proyek ini dibuat untuk tujuan pembelajaran/akademik.

python src/detect.py --source "results/sample_images/lombok.png" --weights runs/detect/models/waste-yolo/weights/best.pt

python src/detect.py --source 0 --weights runs/detect/models/waste-yolo/weights/best.pt
