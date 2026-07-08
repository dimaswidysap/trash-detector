"""
train.py
Script untuk melatih (fine-tune) model YOLOv8 pada dataset deteksi sampah
organik / anorganik.

Contoh penggunaan:
    python src/train.py --data data/data.yaml --epochs 50 --imgsz 640 --model yolov8n.pt
"""

import argparse
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Training YOLO - Deteksi Sampah Organik/Anorganik")
    parser.add_argument("--data", type=str, default="data/data.yaml", help="Path ke file data.yaml")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Model dasar (pretrained) yang dipakai")
    parser.add_argument("--epochs", type=int, default=50, help="Jumlah epoch training")
    parser.add_argument("--imgsz", type=int, default=640, help="Ukuran gambar input")
    parser.add_argument("--batch", type=int, default=16, help="Ukuran batch")
    parser.add_argument("--project", type=str, default="models", help="Folder output hasil training")
    parser.add_argument("--name", type=str, default="waste-yolo", help="Nama run/eksperimen")
    return parser.parse_args()


def main():
    args = parse_args()

    # Load model dasar (pretrained COCO) untuk transfer learning
    model = YOLO(args.model)

    # Mulai training
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
    )

    # Evaluasi otomatis di data validasi setelah training selesai
    metrics = model.val()
    print("Hasil evaluasi (mAP, precision, recall):")
    print(metrics)


if __name__ == "__main__":
    main()
