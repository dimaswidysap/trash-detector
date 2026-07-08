"""
detect.py
Script untuk menjalankan deteksi sampah organik/anorganik menggunakan model
YOLO yang sudah dilatih. Mendukung input berupa gambar, video, atau webcam
secara real-time.

Contoh penggunaan:
    # Deteksi pada satu gambar
    python src/detect.py --source contoh.jpg --weights models/waste-yolo/weights/best.pt

    # Deteksi pada video
    python src/detect.py --source video.mp4 --weights models/waste-yolo/weights/best.pt

    # Deteksi real-time via webcam
    python src/detect.py --source 0 --weights models/waste-yolo/weights/best.pt
"""

import argparse
import cv2
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Deteksi Sampah Organik/Anorganik dengan YOLO")
    parser.add_argument("--weights", type=str, default="models/waste-yolo/weights/best.pt",
                         help="Path ke file bobot model (.pt) hasil training")
    parser.add_argument("--source", type=str, default="0",
                         help="Sumber input: path gambar, path video, atau '0' untuk webcam")
    parser.add_argument("--conf", type=float, default=0.4, help="Ambang batas confidence")
    parser.add_argument("--save", action="store_true", help="Simpan hasil deteksi ke folder results/")
    return parser.parse_args()


def hitung_ringkasan(results, model):
    """Menghitung jumlah objek organik vs anorganik yang terdeteksi pada satu frame."""
    ringkasan = {}
    for box in results.boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        ringkasan[label] = ringkasan.get(label, 0) + 1
    return ringkasan


def main():
    args = parse_args()
    model = YOLO(args.weights)

    # Sumber webcam ditandai dengan angka (misalnya "0")
    source = int(args.source) if args.source.isdigit() else args.source

    is_image = isinstance(source, str) and source.lower().endswith((".jpg", ".jpeg", ".png"))

    if is_image:
        # Mode gambar tunggal
        results = model.predict(source=source, conf=args.conf, save=args.save, project="results", name="predict")
        r = results[0]
        annotated = r.plot()
        print("Ringkasan deteksi:", hitung_ringkasan(r, model))
        cv2.imshow("Deteksi Sampah - Gambar", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        # Mode video / webcam (real-time, frame per frame)
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"Tidak dapat membuka sumber: {source}")
            return

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = model.predict(source=frame, conf=args.conf, verbose=False)
            r = results[0]
            annotated = r.plot()

            ringkasan = hitung_ringkasan(r, model)
            teks = " | ".join(f"{k}: {v}" for k, v in ringkasan.items()) or "Tidak ada objek terdeteksi"
            cv2.putText(annotated, teks, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            cv2.imshow("Deteksi Sampah - Video/Webcam (tekan 'q' untuk keluar)", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
