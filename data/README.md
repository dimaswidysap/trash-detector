# Struktur Dataset

Letakkan dataset kamu (format YOLO) di folder ini dengan struktur seperti berikut:

```
data/
├── train/
│   ├── images/       # file .jpg / .png untuk training
│   └── labels/       # file .txt anotasi YOLO (satu file per gambar)
├── valid/
│   ├── images/
│   └── labels/
├── test/              # opsional
│   ├── images/
│   └── labels/
└── data.yaml
```

## Format Label (YOLO)

Setiap file `.txt` di folder `labels/` berisi satu baris per objek dengan format:

```
<class_id> <x_center> <y_center> <width> <height>
```

Semua nilai koordinat dinormalisasi (0–1) terhadap ukuran gambar.

Contoh (`gambar1.txt`):

```
0 0.512 0.483 0.220 0.310
1 0.125 0.660 0.150 0.200
```

Artinya: 1 objek kelas `organik` (id 0) dan 1 objek kelas `anorganik` (id 1).

## Cara Mendapatkan Dataset

Kamu bisa membuat dataset sendiri atau mengambil dari sumber publik, lalu export dalam format **YOLOv8**, misalnya melalui:

- [Roboflow Universe](https://universe.roboflow.com) — cari kata kunci "waste classification" / "garbage detection"
- [Kaggle Datasets](https://www.kaggle.com/datasets) — cari "organic and recyclable waste"

Setelah dataset diunduh (biasanya dalam format zip berisi `train/valid/test`), cukup salin isinya ke folder `data/` ini, lalu sesuaikan `data.yaml` jika nama kelas berbeda.
