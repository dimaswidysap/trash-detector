"""
app.py
Aplikasi demo interaktif (Streamlit) untuk mempresentasikan model deteksi
sampah organik/anorganik. Cocok digunakan saat mini expo/demo langsung.

Cara menjalankan:
    streamlit run app.py
"""

import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import tempfile
import cv2

st.set_page_config(page_title="Deteksi Sampah Organik/Anorganik", page_icon="♻️", layout="centered")

st.title("♻️ Deteksi Sampah Organik & Anorganik")
st.write(
    "Aplikasi ini menggunakan model **YOLO** untuk mendeteksi dan mengklasifikasikan "
    "sampah ke dalam dua kategori: **organik** dan **anorganik**."
)

WEIGHTS_PATH = "models/waste-yolo/weights/best.pt"


@st.cache_resource
def load_model(weights_path):
    return YOLO(weights_path)


with st.sidebar:
    st.header("Pengaturan")
    weights_path = st.text_input("Path model (.pt)", value=WEIGHTS_PATH)
    conf_threshold = st.slider("Confidence threshold", 0.1, 0.9, 0.4, 0.05)

try:
    model = load_model(weights_path)
    st.sidebar.success("Model berhasil dimuat ✅")
except Exception as e:
    st.sidebar.error(f"Gagal memuat model: {e}")
    st.stop()

tab_gambar, tab_video, tab_webcam = st.tabs(["🖼️ Gambar", "🎞️ Video", "📷 Webcam"])

# ---------------- Tab Gambar ----------------
with tab_gambar:
    file_gambar = st.file_uploader("Unggah gambar sampah", type=["jpg", "jpeg", "png"])
    if file_gambar is not None:
        image = Image.open(file_gambar).convert("RGB")
        st.image(image, caption="Gambar asli", use_column_width=True)

        if st.button("Jalankan Deteksi", key="btn_gambar"):
            results = model.predict(np.array(image), conf=conf_threshold)
            r = results[0]
            annotated = r.plot()[:, :, ::-1]  # BGR -> RGB
            st.image(annotated, caption="Hasil deteksi", use_column_width=True)

            ringkasan = {}
            for box in r.boxes:
                label = model.names[int(box.cls[0])]
                ringkasan[label] = ringkasan.get(label, 0) + 1

            if ringkasan:
                st.subheader("Ringkasan Deteksi")
                for label, jumlah in ringkasan.items():
                    st.write(f"- **{label}**: {jumlah} objek")
            else:
                st.info("Tidak ada objek terdeteksi.")

# ---------------- Tab Video ----------------
with tab_video:
    file_video = st.file_uploader("Unggah video", type=["mp4", "mov", "avi"])
    if file_video is not None and st.button("Proses Video", key="btn_video"):
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(file_video.read())

        cap = cv2.VideoCapture(tfile.name)
        stframe = st.empty()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            results = model.predict(frame, conf=conf_threshold, verbose=False)
            annotated = results[0].plot()[:, :, ::-1]
            stframe.image(annotated, use_column_width=True)

        cap.release()
        st.success("Selesai memproses video.")

# ---------------- Tab Webcam ----------------
with tab_webcam:
    st.write("Ambil gambar langsung dari kamera perangkat untuk demo saat presentasi.")
    snapshot = st.camera_input("Ambil gambar dari webcam")
    if snapshot is not None:
        image = Image.open(snapshot).convert("RGB")
        results = model.predict(np.array(image), conf=conf_threshold)
        annotated = results[0].plot()[:, :, ::-1]
        st.image(annotated, caption="Hasil deteksi webcam", use_column_width=True)
