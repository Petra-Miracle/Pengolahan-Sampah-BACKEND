"""
Modul klasifikasi sampah.

STATUS: PIPELINE NYATA (preprocessing + segmentasi + ekstraksi fitur
+ klasifikasi berbasis fitur) -- BUKAN LAGI DUMMY ACAK.

Pipeline ini menerapkan teknik-teknik yang sudah dipelajari & diuji
dari program kelompok lain (lihat Tes_Program_Rekan/Note.md):
- Preprocessing: Contrast Stretching & Histogram Equalization
  (Marni_1, Lado_6), reduksi derau (Yuni_5, Tomi_3) -> model/preprocessing.py
- Segmentasi: Otsu thresholding + morfologi (Yuni_5) -> model/segmentation.py
- Ekstraksi fitur: warna, tekstur GLCM, bentuk (deteksi tepi dari
  Yuni_5/Lado_6/Stenlion_2) -> model/features.py

Klasifikasi akhir (model/rules.py) masih berbasis centroid yang
diperkirakan manual, BUKAN model yang dilatih dari dataset
sungguhan, karena dataset Fase 1 (roadmap) belum ada.

Begitu dataset sudah terkumpul dan model (KNN/SVM/Random Forest)
sudah dilatih di Colab:
1. Latih model memakai fitur dari `model/features.extract_features()`
   -- WAJIB persis sama supaya hasil training cocok saat deploy.
2. Load `model.pkl` + `label_encoder.pkl` sekali di level modul ini
   (bukan di dalam classify_image, supaya tidak di-load ulang tiap request).
3. Ganti panggilan `rules.classify_features(feature_vector)` di bawah
   dengan `model.predict_proba(vektor_fitur)` -> ambil kelas dengan
   confidence tertinggi, decode label lewat
   `label_encoder.inverse_transform`.

Kontrak return value classify_image() (dict dengan key: kelas,
label, warna_tempat_sampah, deskripsi, confidence, mask_url) tetap
dipertahankan, jadi frontend tidak perlu diubah.
"""

from model import features as features_mod
from model import preprocessing
from model import rules
from model import segmentation

# Daftar kelas -- sesuaikan dengan kelas final hasil Fase 1
# (harus persis sama urutan/nama dengan label_encoder yang dipakai saat training).
CLASSES = [
    {
        "key": "organik",
        "label": "Organik",
        "warna_tempat_sampah": "Hijau",
        "deskripsi": "Sisa makanan, daun, ranting -- bisa dikompos.",
    },
    {
        "key": "plastik",
        "label": "Anorganik - Plastik",
        "warna_tempat_sampah": "Kuning",
        "deskripsi": "Botol/kemasan plastik -- bisa didaur ulang.",
    },
    {
        "key": "kertas",
        "label": "Anorganik - Kertas",
        "warna_tempat_sampah": "Kuning",
        "deskripsi": "Kertas, kardus, koran -- bisa didaur ulang.",
    },
    {
        "key": "logam",
        "label": "Anorganik - Logam",
        "warna_tempat_sampah": "Kuning",
        "deskripsi": "Kaleng, tutup botol logam -- bisa didaur ulang.",
    },
    {
        "key": "kaca",
        "label": "Anorganik - Kaca",
        "warna_tempat_sampah": "Kuning",
        "deskripsi": "Botol/pecahan kaca -- daur ulang khusus, hati-hati pecahan tajam.",
    },
    {
        "key": "b3",
        "label": "B3 (Bahan Berbahaya)",
        "warna_tempat_sampah": "Merah",
        "deskripsi": "Baterai, elektronik, bahan kimia -- perlu penanganan khusus, jangan dicampur.",
    },
]

_CLASS_BY_KEY = {kelas["key"]: kelas for kelas in CLASSES}


def classify_image(image_bytes: bytes) -> dict:
    """Klasifikasikan satu gambar sampah lewat pipeline nyata:
    preprocessing -> segmentasi -> ekstraksi fitur -> klasifikasi.

    Lihat docstring modul untuk keterbatasan tiap tahap dan cara
    mengganti tahap klasifikasi dengan model hasil training asli.
    """
    bgr = preprocessing.decode_image(image_bytes)  # raise ValueError kalau bukan gambar valid
    bgr = preprocessing.preprocess(bgr)

    mask = segmentation.segment_foreground(bgr)
    feature_vector = features_mod.extract_features(bgr, mask)

    kelas_key, confidence = rules.classify_features(feature_vector)
    kelas = _CLASS_BY_KEY[kelas_key]

    return {
        "kelas": kelas["key"],
        "label": kelas["label"],
        "warna_tempat_sampah": kelas["warna_tempat_sampah"],
        "deskripsi": kelas["deskripsi"],
        "confidence": confidence,
        "mask_url": segmentation.mask_to_data_url(mask),
    }
